"""Tests for text embeddings: BaseEmbedder contract, the three backends, registry selection, CLI."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from typing import Any, ClassVar

import httpx
import ollama
import pytest
from google import genai
from google.genai import errors as genai_errors

from pyllmrouter import base, cli, registry
from pyllmrouter.base import Provider, ProviderStatus
from pyllmrouter.embeddings import BaseEmbedder
from pyllmrouter.errors import (
    InvalidRequestError,
    LLMError,
    NoProviderAvailableError,
    ProviderUnavailableError,
    TransientLLMError,
)
from pyllmrouter.providers import embedders
from pyllmrouter.providers.embedders import GeminiEmbedder, LlamaCppEmbedder, OllamaEmbedder


class FakeEmbedder(BaseEmbedder):
    """Deterministic embedder: the vector of a text is ``[len(text), 1.0]``."""

    provider: ClassVar[Provider] = Provider.OLLAMA
    default_model: ClassVar[str] = "fake-embed"
    model_env: ClassVar[tuple[str, ...]] = ("FAKE_EMBED_MODEL",)
    default_batch_size: ClassVar[int] = 2

    def __init__(self, model=None, *, batch_size=None, fail_first=None, answer=None):
        super().__init__(model, batch_size=batch_size)
        self.fail_first = fail_first
        self.answer = answer
        self.calls: list[list[str]] = []
        self._lock = threading.Lock()

    @classmethod
    def check_available(cls, model=None):
        return ProviderStatus(cls.provider, True, "fake")

    def _embed_batch(self, texts):
        with self._lock:
            self.calls.append(list(texts))
            attempt = len(self.calls)
        if self.fail_first and attempt <= self.fail_first[0]:
            raise self.fail_first[1]
        if self.answer is not None:
            return self.answer(texts)
        return [[float(len(t)), 1.0] for t in texts]


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(base, "_sleep", recorded.append)
    return recorded


class TestBaseEmbedder:
    def test_model_resolution(self, monkeypatch):
        assert FakeEmbedder().model == "fake-embed"
        monkeypatch.setenv("FAKE_EMBED_MODEL", "from-env")
        assert FakeEmbedder().model == "from-env"
        assert FakeEmbedder("  explicit ").model == "explicit"

    def test_signature_identifies_the_embedding_space(self):
        assert FakeEmbedder("m1").signature == "ollama:m1"

    def test_embeds_in_order_and_batches_requests(self):
        embedder = FakeEmbedder()  # batch size 2
        vectors = embedder.embed(["a", "bb", "ccc", "dddd", "eeeee"])
        assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0], [5.0, 1.0]]
        assert embedder.calls == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]

    def test_custom_batch_size(self):
        embedder = FakeEmbedder(batch_size=10)
        embedder.embed(["x"] * 7)
        assert len(embedder.calls) == 1

    @pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True])
    def test_batch_size_validation(self, bad):
        with pytest.raises(InvalidRequestError, match="batch_size"):
            FakeEmbedder(batch_size=bad)

    def test_empty_input_returns_empty_without_calling_the_backend(self):
        embedder = FakeEmbedder()
        assert embedder.embed([]) == []
        assert embedder.calls == []

    def test_embed_one(self):
        assert FakeEmbedder().embed_one("abc") == [3.0, 1.0]

    def test_accepts_any_iterable_of_strings(self):
        assert FakeEmbedder().embed(("a", "bb")) == [[1.0, 1.0], [2.0, 1.0]]
        assert FakeEmbedder().embed(t for t in ["a"]) == [[1.0, 1.0]]

    @pytest.mark.parametrize("bad", ["a bare string", b"bytes", 5, None])
    def test_a_bare_string_or_non_iterable_is_rejected(self, bad):
        with pytest.raises(InvalidRequestError, match="sequence of strings"):
            FakeEmbedder().embed(bad)

    @pytest.mark.parametrize("item", ["", "   ", "\n", None, 3, b"x"])
    def test_blank_or_non_string_items_are_rejected_before_any_request(self, item):
        embedder = FakeEmbedder()
        with pytest.raises(InvalidRequestError, match=r"texts\[1\]"):
            embedder.embed(["ok", item])
        assert embedder.calls == []

    def test_transient_failures_are_retried_with_backoff(self, sleeps):
        embedder = FakeEmbedder(fail_first=(2, TransientLLMError("hiccup")))
        assert embedder.embed(["ab"]) == [[2.0, 1.0]]
        assert len(embedder.calls) == 3
        assert 0.5 <= sleeps[0] < 0.75
        assert 1.0 <= sleeps[1] < 1.25

    def test_gives_up_after_max_retries(self, sleeps):
        embedder = FakeEmbedder(fail_first=(99, TransientLLMError("down")))
        with pytest.raises(TransientLLMError):
            embedder.embed(["ab"])
        assert len(embedder.calls) == 3  # first attempt + 2 retries

    def test_non_transient_errors_are_not_retried(self, sleeps):
        embedder = FakeEmbedder(fail_first=(99, LLMError("bad model")))
        with pytest.raises(LLMError, match="bad model"):
            embedder.embed(["ab"])
        assert len(embedder.calls) == 1
        assert sleeps == []

    def test_unexpected_exceptions_are_wrapped(self):
        with pytest.raises(LLMError, match="embedding request failed: weird") as info:
            FakeEmbedder(fail_first=(99, ValueError("weird"))).embed(["ab"])
        assert isinstance(info.value.__cause__, ValueError)

    @pytest.mark.parametrize(
        ("answer", "message"),
        [
            (lambda texts: [[1.0]], "returned 1 embeddings for 2 texts"),
            (lambda texts: [[1.0], []], "empty or non-finite"),
            (lambda texts: [[1.0], None], "empty or non-finite"),
            (lambda texts: [[1.0], [float("nan")]], "empty or non-finite"),
            (lambda texts: [[1.0], [float("inf")]], "empty or non-finite"),
            (lambda texts: "not a list", "returned 0 embeddings"),
        ],
    )
    def test_malformed_backend_answers_are_rejected(self, answer, message):
        with pytest.raises(LLMError, match=message):
            FakeEmbedder(answer=answer).embed(["a", "b"])

    def test_vectors_of_different_dimensions_are_rejected(self):
        def answer(texts):
            return [[1.0] * (3 if "x" in t else 2) for t in texts]

        with pytest.raises(LLMError, match="different dimensions"):
            FakeEmbedder(answer=answer, batch_size=1).embed(["a", "x"])

    def test_integers_are_converted_to_floats(self):
        vectors = FakeEmbedder(answer=lambda texts: [[1, 2] for _ in texts]).embed(["a"])
        assert vectors == [[1.0, 2.0]]
        assert all(isinstance(x, float) for x in vectors[0])

    def test_verify_connection(self):
        assert FakeEmbedder().verify_connection() is True
        assert FakeEmbedder(fail_first=(99, LLMError("down"))).verify_connection() is False

    def test_repr_has_no_credentials(self):
        assert repr(FakeEmbedder("m")) == "FakeEmbedder(model='m', batch_size=2)"


class TestAsyncAndThreads:
    def test_aembed(self):
        assert asyncio.run(FakeEmbedder().aembed(["a", "bb"])) == [[1.0, 1.0], [2.0, 1.0]]

    def test_aembed_errors_propagate(self):
        with pytest.raises(InvalidRequestError):
            asyncio.run(FakeEmbedder().aembed([""]))

    def test_a_shared_embedder_serves_threads_in_parallel(self):
        barrier = threading.Barrier(4, timeout=10)

        class Rendezvous(FakeEmbedder):
            def _embed_batch(self, texts):
                barrier.wait()  # only passes if four calls are in flight at the same time
                return super()._embed_batch(texts)

        shared = Rendezvous(batch_size=10)
        results: list[list] = []
        threads = [threading.Thread(target=lambda i=i: results.append(shared.embed(["x" * (i + 1)]))) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert sorted(r[0][0] for r in results) == [1.0, 2.0, 3.0, 4.0]

    def test_concurrent_calls_get_their_own_results(self):
        shared = FakeEmbedder(batch_size=3)
        outputs: dict[int, list] = {}

        def work(i):
            outputs[i] = shared.embed(["a" * (i + 1)] * 5)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert all(outputs[i] == [[float(i + 1), 1.0]] * 5 for i in range(12))

    def test_many_async_calls_in_parallel(self):
        embedder = FakeEmbedder()

        async def main():
            return await asyncio.gather(*(embedder.aembed([f"{'x' * (i + 1)}"]) for i in range(20)))

        results = asyncio.run(main())
        assert [r[0][0] for r in results] == [float(i + 1) for i in range(20)]


# ----------------------------------------------------------------------------- Ollama
class TestOllamaEmbedder:
    def _client(self, monkeypatch, *, embeddings=None, error=None):
        seen = {}

        class Client:
            def __init__(self, host, timeout):
                seen.update(host=host, timeout=timeout)

            def embed(self, model, input):
                seen.setdefault("calls", []).append((model, list(input)))
                if error:
                    raise error
                return SimpleNamespace(embeddings=embeddings(input) if embeddings else [[1.0, 2.0] for _ in input])

        monkeypatch.setattr(ollama, "Client", Client)
        return seen

    def test_defaults_and_environment(self, monkeypatch):
        embedder = OllamaEmbedder()
        assert (embedder.model, embedder.base_url, embedder.batch_size) == (
            "nomic-embed-text",
            "http://localhost:11434",
            32,
        )
        monkeypatch.setenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:4b")
        assert OllamaEmbedder().model == "qwen3-embedding:4b"
        assert OllamaEmbedder("x", "http://box:1/").base_url == "http://box:1"

    def test_embeds_with_the_official_client(self, monkeypatch):
        seen = self._client(monkeypatch)
        embedder = OllamaEmbedder("m", "http://h:1", batch_size=2, timeout=7)
        assert embedder.embed(["a", "b", "c"]) == [[1.0, 2.0]] * 3
        assert seen["host"] == "http://h:1"
        assert seen["timeout"] == 7
        assert seen["calls"] == [("m", ["a", "b"]), ("m", ["c"])]

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_busy_statuses_are_transient(self, monkeypatch, status, sleeps):
        self._client(monkeypatch, error=ollama.ResponseError("busy", status))
        with pytest.raises(TransientLLMError, match=f"Ollama HTTP {status}"):
            OllamaEmbedder("m").embed(["a"])

    def test_missing_model_is_final(self, monkeypatch, sleeps):
        self._client(monkeypatch, error=ollama.ResponseError("model not found", 404))
        with pytest.raises(LLMError, match="HTTP 404") as info:
            OllamaEmbedder("m").embed(["a"])
        assert not isinstance(info.value, TransientLLMError)
        assert sleeps == []

    def test_connection_failures_are_transient(self, monkeypatch, sleeps):
        self._client(monkeypatch, error=ConnectionError("refused"))
        with pytest.raises(TransientLLMError, match="Cannot reach Ollama"):
            OllamaEmbedder("m").embed(["a"])
        assert len(sleeps) == 2

    def test_missing_package_is_reported(self, monkeypatch):
        def missing(*_a):
            raise ProviderUnavailableError("ollama missing")

        monkeypatch.setattr(embedders, "require_module", missing)
        with pytest.raises(ProviderUnavailableError):
            OllamaEmbedder("m").embed(["a"])

    @pytest.mark.parametrize(
        ("model", "names", "expected"),
        [
            ("qwen3-embedding:4b", ["qwen3-embedding:4b"], True),
            ("nomic-embed-text", ["nomic-embed-text:latest"], True),
            ("nomic-embed-text", ["nomic-embed-text:v1.5"], False),
            ("qwen3-embedding:4b", ["qwen3-embedding:8b"], False),
            ("m", [], False),
        ],
    )
    def test_model_presence_matching(self, model, names, expected):
        assert embedders._pulled(model, names) is expected

    def _tags(self, monkeypatch, names):
        monkeypatch.setattr(
            embedders.httpx,
            "get",
            lambda url, **k: httpx.Response(
                200, json={"models": [{"name": n} for n in names]}, request=httpx.Request("GET", url)
            ),
        )

    def test_probe_ready(self, monkeypatch):
        self._tags(monkeypatch, ["qwen3-embedding:4b"])
        status = OllamaEmbedder.check_available("qwen3-embedding:4b")
        assert status.available is True
        assert "qwen3-embedding:4b" in status.detail

    def test_probe_model_not_pulled_tells_how_to_fix_it(self, monkeypatch):
        self._tags(monkeypatch, ["llama3:8b"])
        status = OllamaEmbedder.check_available("qwen3-embedding:4b")
        assert status.available is False
        assert "ollama pull qwen3-embedding:4b" in status.detail

    def test_probe_uses_env_then_default_model(self, monkeypatch):
        self._tags(monkeypatch, ["nomic-embed-text:latest"])
        assert OllamaEmbedder.check_available().available is True  # class default
        self._tags(monkeypatch, ["other:1"])
        monkeypatch.setenv("OLLAMA_EMBED_MODEL", "other:1")
        assert OllamaEmbedder.check_available().available is True  # env

    def test_probe_unreachable_and_http_error(self, monkeypatch):
        def refuse(*_a, **_k):
            raise httpx.ConnectError("refused")

        monkeypatch.setattr(embedders.httpx, "get", refuse)
        assert "not reachable" in OllamaEmbedder.check_available().detail
        monkeypatch.setattr(
            embedders.httpx, "get", lambda url, **k: httpx.Response(500, request=httpx.Request("GET", url))
        )
        assert OllamaEmbedder.check_available().available is False

    def test_probe_without_package(self, monkeypatch):
        monkeypatch.setattr(embedders, "module_available", lambda _m: False)
        assert "not installed" in OllamaEmbedder.check_available().detail


# ----------------------------------------------------------------------------- llama.cpp
class TestLlamaCppEmbedder:
    def _post(self, monkeypatch, *, status=200, payload=None, error=None):
        seen = {}

        def post(url, **kwargs):
            seen.update(url=url, **kwargs)
            if error:
                raise error
            return httpx.Response(status, json=payload, request=httpx.Request("POST", url))

        monkeypatch.setattr(embedders.httpx, "post", post)
        return seen

    def test_server_resolution(self, monkeypatch):
        assert LlamaCppEmbedder().base_url == "http://localhost:8080"
        monkeypatch.setenv("LLAMACPP_SERVER", "chat-box:1")
        assert LlamaCppEmbedder().base_url == "http://chat-box:1"
        monkeypatch.setenv("LLAMACPP_EMBED_SERVER", "emb-box:2/")
        assert LlamaCppEmbedder().base_url == "http://emb-box:2"  # the dedicated embedding server wins
        assert LlamaCppEmbedder(base_url="http://x:3/").base_url == "http://x:3"

    def test_posts_to_the_openai_compatible_endpoint_and_orders_by_index(self, monkeypatch):
        payload = {"data": [{"index": 1, "embedding": [2.0, 2.0]}, {"index": 0, "embedding": [1.0, 1.0]}]}
        seen = self._post(monkeypatch, payload=payload)
        monkeypatch.setenv("LLAMACPP_API_KEY", "secret")
        vectors = LlamaCppEmbedder("m", "http://h:1").embed(["a", "b"])
        assert vectors == [[1.0, 1.0], [2.0, 2.0]]
        assert seen["url"] == "http://h:1/v1/embeddings"
        assert seen["json"] == {"input": ["a", "b"], "model": "m"}
        assert seen["headers"] == {"Authorization": "Bearer secret"}

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_busy_statuses_are_transient(self, monkeypatch, status, sleeps):
        self._post(monkeypatch, status=status, payload={"error": "busy"})
        with pytest.raises(TransientLLMError, match=f"HTTP {status}"):
            LlamaCppEmbedder().embed(["a"])

    def test_client_errors_are_final(self, monkeypatch, sleeps):
        self._post(monkeypatch, status=400, payload={"error": "embeddings not supported"})
        with pytest.raises(LLMError, match="HTTP 400") as info:
            LlamaCppEmbedder().embed(["a"])
        assert not isinstance(info.value, TransientLLMError)

    def test_transport_errors_are_transient(self, monkeypatch, sleeps):
        self._post(monkeypatch, error=httpx.ConnectError("refused"))
        with pytest.raises(TransientLLMError, match="Cannot reach llama-server"):
            LlamaCppEmbedder(base_url="http://h:1").embed(["a"])

    @pytest.mark.parametrize("payload", [{"nope": 1}, {"data": [{"index": 0}]}, {"data": None}, ["x"]])
    def test_unexpected_answers_hint_at_the_embeddings_flag(self, monkeypatch, payload):
        self._post(monkeypatch, payload=payload)
        with pytest.raises(LLMError, match="--embeddings"):
            LlamaCppEmbedder().embed(["a"])

    def test_probe_uses_the_embedding_server(self, monkeypatch):
        seen = []

        def health(url):
            seen.append(url)
            return True, "ready"

        monkeypatch.setattr(embedders, "server_health", health)
        monkeypatch.setenv("LLAMACPP_EMBED_SERVER", "emb:9")
        assert LlamaCppEmbedder.check_available("ignored").available is True
        assert seen == ["http://emb:9"]


# ----------------------------------------------------------------------------- Gemini
class TestGeminiEmbedder:
    @pytest.fixture
    def fake_genai(self, monkeypatch):
        state = SimpleNamespace(calls=[], error=None, attempts=0, http_options=None, api_key=None)

        class Models:
            def embed_content(self, model, contents, config):
                state.calls.append((model, list(contents), config))
                if state.error:
                    raise state.error
                return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(len(c)), 0.5]) for c in contents])

        def factory(api_key=None, http_options=None):
            state.attempts += 1
            state.api_key, state.http_options = api_key, http_options
            return SimpleNamespace(models=Models())

        monkeypatch.setattr(genai, "Client", factory)
        monkeypatch.setenv("GEMINI_API_KEY", "g-test")
        return state

    def test_requires_a_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ProviderUnavailableError, match="GEMINI_API_KEY"):
            GeminiEmbedder()

    def test_google_api_key_alias_and_defaults(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "alias")
        embedder = GeminiEmbedder()
        assert (embedder.api_key, embedder.model, embedder.batch_size) == ("alias", "gemini-embedding-001", 100)
        monkeypatch.setenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
        assert GeminiEmbedder().model == "gemini-embedding-2"

    def test_embeds_with_config_and_a_timeout(self, fake_genai):
        embedder = GeminiEmbedder("m", task_type="RETRIEVAL_DOCUMENT", output_dimensionality=256)
        assert embedder.embed(["a", "bb"]) == [[1.0, 0.5], [2.0, 0.5]]
        model, contents, config = fake_genai.calls[0]
        assert (model, contents) == ("m", ["a", "bb"])
        assert config.task_type == "RETRIEVAL_DOCUMENT"
        assert config.output_dimensionality == 256
        assert fake_genai.api_key == "g-test"
        assert fake_genai.http_options.timeout == 600_000

    def test_large_inputs_are_split_into_requests_of_at_most_100(self, fake_genai):
        GeminiEmbedder("m").embed(["x"] * 250)
        assert [len(c[1]) for c in fake_genai.calls] == [100, 100, 50]

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_busy_statuses_are_retried(self, fake_genai, status, sleeps):
        fake_genai.error = genai_errors.APIError(status, {"error": {"message": "overloaded"}})
        with pytest.raises(TransientLLMError, match=f"Gemini API error {status}: overloaded"):
            GeminiEmbedder("m").embed(["a"])
        assert fake_genai.attempts == 3

    @pytest.mark.parametrize("status", [400, 403, 404])
    def test_client_errors_are_not_retried(self, fake_genai, status, sleeps):
        fake_genai.error = genai_errors.APIError(status, {"error": {"message": "nope"}})
        with pytest.raises(LLMError, match=f"Gemini API error {status}") as info:
            GeminiEmbedder("m").embed(["a"])
        assert not isinstance(info.value, TransientLLMError)
        assert fake_genai.attempts == 1

    def test_empty_embedding_values_are_rejected(self, fake_genai, monkeypatch):
        fake_genai.error = None
        monkeypatch.setattr(
            genai,
            "Client",
            lambda **_k: SimpleNamespace(
                models=SimpleNamespace(
                    embed_content=lambda **_k2: SimpleNamespace(embeddings=[SimpleNamespace(values=None)])
                )
            ),
        )
        with pytest.raises(LLMError, match="empty or non-finite"):
            GeminiEmbedder("m").embed(["a"])

    def test_probe(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        assert GeminiEmbedder.check_available().available is False
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        assert GeminiEmbedder.check_available("anything").available is True
        monkeypatch.setattr(embedders, "module_available", lambda _m: False)
        assert "not installed" in GeminiEmbedder.check_available().detail


# ----------------------------------------------------------------------------- registry
def _only_embedders(monkeypatch, available: set[Provider]) -> list[tuple[Provider, str | None]]:
    """Make probe_embedder report exactly ``available``; record the (provider, model) probed."""
    calls: list[tuple[Provider, str | None]] = []

    def fake_probe(provider, model=None, *, models=None, default_models=None):
        provider = registry.normalize_provider(provider)
        calls.append(
            (
                provider,
                registry._embedding_model(
                    registry.get_embedder_class(provider), provider, model, models, default_models
                ),
            )
        )
        return ProviderStatus(provider, provider in available, "stub")

    monkeypatch.setattr(registry, "probe_embedder", fake_probe)
    return calls


class TestEmbeddingRegistry:
    def test_only_providers_with_an_embeddings_api_are_listed_in_priority_order(self):
        assert registry.embedding_provider_names() == ["gemini", "ollama", "llamacpp"]

    @pytest.mark.parametrize("name", ["anthropic", "claude", "codex", "antigravity", "claude-agent-token"])
    def test_providers_without_embeddings_say_so_and_list_the_capable_ones(self, name):
        with pytest.raises(ProviderUnavailableError, match="no embeddings API") as info:
            registry.get_embedder_class(name)
        assert "gemini, ollama, llamacpp" in str(info.value)

    def test_classes(self):
        assert registry.get_embedder_class("gemini") is GeminiEmbedder
        assert registry.get_embedder_class("ollama") is OllamaEmbedder
        assert registry.get_embedder_class("llama.cpp") is LlamaCppEmbedder

    def test_probe_of_an_incapable_provider_is_a_status_not_an_exception(self):
        status = registry.probe_embedder("anthropic")
        assert status.available is False
        assert "no embeddings API" in status.detail

    def test_probe_never_raises(self, monkeypatch):
        class Crashing:
            model_env = ()

            @staticmethod
            def check_available(model=None):
                raise RuntimeError("probe bug")

        monkeypatch.setattr(registry, "get_embedder_class", lambda _p: Crashing)
        status = registry.probe_embedder("ollama")
        assert status.available is False
        assert "probe bug" in status.detail

    def test_probe_embedders_covers_the_capable_providers(self, monkeypatch):
        _only_embedders(monkeypatch, set())
        assert [s.provider.value for s in registry.probe_embedders()] == ["gemini", "ollama", "llamacpp"]

    def test_detection_order_and_early_exit(self, monkeypatch):
        calls = _only_embedders(monkeypatch, {Provider.OLLAMA, Provider.LLAMACPP})
        assert registry.detect_embedding_provider() is Provider.OLLAMA
        assert [p for p, _m in calls] == [Provider.GEMINI, Provider.OLLAMA]

    def test_detection_failure_lists_every_reason(self, monkeypatch):
        _only_embedders(monkeypatch, set())
        with pytest.raises(NoProviderAvailableError) as info:
            registry.detect_embedding_provider()
        assert [s.provider.value for s in info.value.statuses] == ["gemini", "ollama", "llamacpp"]

    def test_detection_probes_the_model_the_application_will_use(self, monkeypatch):
        calls = _only_embedders(monkeypatch, {Provider.OLLAMA})
        registry.detect_embedding_provider(default_models={"ollama": "qwen3-embedding:4b"})
        assert (Provider.OLLAMA, "qwen3-embedding:4b") in calls

    def test_explicit_provider_is_never_probed(self, monkeypatch):
        calls = _only_embedders(monkeypatch, {Provider.GEMINI})
        assert registry.resolve_embedding_provider("llamacpp") is Provider.LLAMACPP
        assert calls == []

    def test_environment_variable_selects_the_provider_without_probing(self, monkeypatch):
        calls = _only_embedders(monkeypatch, {Provider.GEMINI})
        monkeypatch.setenv("pyllmrouter_EMBEDDING_PROVIDER", "ollama")
        assert registry.resolve_embedding_provider() is Provider.OLLAMA
        assert registry.resolve_embedding_provider("gemini") is Provider.GEMINI  # argument wins
        assert calls == []

    @pytest.mark.parametrize("unset", [None, "", "  ", "auto", "AUTO"])
    def test_unset_values_trigger_detection(self, monkeypatch, unset):
        _only_embedders(monkeypatch, {Provider.OLLAMA})
        assert registry.resolve_embedding_provider(unset) is Provider.OLLAMA

    def test_chat_provider_variable_does_not_leak_into_embeddings(self, monkeypatch):
        _only_embedders(monkeypatch, {Provider.OLLAMA})
        monkeypatch.setenv("pyllmrouter_PROVIDER", "anthropic")
        assert registry.resolve_embedding_provider() is Provider.OLLAMA

    def test_an_incapable_explicit_provider_is_an_error_not_a_fallback(self):
        with pytest.raises(ProviderUnavailableError, match="no embeddings API"):
            registry.create_embedder("anthropic")

    def test_create_embedder_explicit(self):
        embedder = registry.create_embedder("ollama", "qwen3-embedding:4b", batch_size=4)
        assert isinstance(embedder, OllamaEmbedder)
        assert (embedder.model, embedder.batch_size) == ("qwen3-embedding:4b", 4)

    def test_model_precedence(self, monkeypatch):
        defaults = {"ollama": "app-default"}
        assert registry.create_embedder("ollama", default_models=defaults).model == "app-default"
        assert registry.create_embedder("ollama", "explicit", default_models=defaults).model == "explicit"
        assert registry.create_embedder("ollama", "ignored", models={"ollama": "mapped"}).model == "mapped"
        monkeypatch.setenv("OLLAMA_EMBED_MODEL", "from-env")
        assert registry.create_embedder("ollama", default_models=defaults).model == "from-env"  # env beats app default
        assert registry.create_embedder("ollama", "explicit").model == "explicit"  # explicit beats env

    def test_provider_keyed_dicts_work(self):
        assert registry.create_embedder("ollama", default_models={Provider.OLLAMA: "enum-keyed"}).model == "enum-keyed"

    def test_bad_options_become_llm_errors(self):
        with pytest.raises(LLMError, match="Invalid options for the ollama embedder"):
            registry.create_embedder("ollama", nonsense=1)

    def test_auto_detection_when_nothing_is_set(self, monkeypatch):
        _only_embedders(monkeypatch, {Provider.OLLAMA})
        assert isinstance(registry.create_embedder(), OllamaEmbedder)

    def test_one_shot_embed(self, monkeypatch):
        monkeypatch.setattr(registry, "create_embedder", lambda *_a, **_k: FakeEmbedder())
        assert registry.embed(["ab"]) == [[2.0, 1.0]]

    def test_async_helpers(self, monkeypatch):
        embedder = FakeEmbedder()
        monkeypatch.setattr(registry, "create_embedder", lambda *_a, **_k: embedder)
        assert asyncio.run(registry.acreate_embedder("ollama")) is embedder
        monkeypatch.setattr(
            registry, "probe_embedders", lambda providers=None: [ProviderStatus(Provider.OLLAMA, True, "x")]
        )
        assert len(asyncio.run(registry.aprobe_embedders())) == 1

    def test_describe_marks_the_embedding_capable_providers(self):
        data = registry.describe()
        flags = {p["id"]: p["embeddings"] for p in data["providers"]}
        assert flags == {
            "claude-agent-token": False,
            "claude-agent-login": False,
            "anthropic": False,
            "gemini": True,
            "antigravity": False,
            "codex": False,
            "ollama": True,
            "llamacpp": True,
        }
        assert data["selection"]["embedding_order"] == ["gemini", "ollama", "llamacpp"]
        json.dumps(data)


# ----------------------------------------------------------------------------- CLI
class TestEmbedCli:
    @pytest.fixture
    def fake_create(self, monkeypatch):
        holder: dict[str, Any] = {"embedder": FakeEmbedder("m"), "args": None}

        def create(provider, model):
            holder["args"] = (provider, model)
            return holder["embedder"]

        monkeypatch.setattr(cli, "create_embedder", create)
        return holder

    def test_vectors_as_json(self, fake_create, capsys):
        assert cli.main(["embed", "-p", "ollama", "-m", "m", "ab", "c"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out == {"signature": "ollama:m", "vectors": [[2.0, 1.0], [1.0, 1.0]]}
        assert fake_create["args"] == ("ollama", "m")

    def test_summary(self, fake_create, capsys):
        assert cli.main(["embed", "--summary", "abc"]) == 0
        assert json.loads(capsys.readouterr().out) == {"signature": "ollama:m", "count": 1, "dimensions": 2}

    def test_texts_from_stdin_lines(self, fake_create, monkeypatch, capsys):
        import io

        monkeypatch.setattr("sys.stdin", io.StringIO("one\n\ntwo\n"))
        assert cli.main(["embed", "--summary"]) == 0
        assert json.loads(capsys.readouterr().out)["count"] == 2  # blank lines are skipped

    def test_no_text_is_a_usage_error(self, fake_create, monkeypatch, capsys):
        import io

        monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
        assert cli.main(["embed"]) == 2
        assert "no text given" in capsys.readouterr().err

    def test_errors_exit_with_1(self, monkeypatch, capsys):
        def fail(*_a):
            raise ProviderUnavailableError("no embedder")

        monkeypatch.setattr(cli, "create_embedder", fail)
        assert cli.main(["embed", "x"]) == 1
        assert "no embedder" in capsys.readouterr().err

    def test_providers_embeddings_flag(self, monkeypatch, capsys):
        statuses = [ProviderStatus(Provider.GEMINI, True, "key set"), ProviderStatus(Provider.OLLAMA, False, "down")]
        monkeypatch.setattr(cli, "probe_embedders", lambda: statuses)
        assert cli.main(["providers", "--embeddings"]) == 0
        out = capsys.readouterr().out
        assert "1. [OK ] gemini" in out
        assert "2. [-- ] ollama" in out
