"""Retries, input validation, the async bridge, and transient-error mapping of the local backends."""

from __future__ import annotations

import asyncio
import subprocess
import threading
from contextlib import contextmanager

import httpx
import ollama
import pytest

from pyllmrouter import base
from pyllmrouter.bridge import aiterate_sync
from pyllmrouter.errors import InvalidRequestError, LLMError, TransientLLMError
from pyllmrouter.providers import llamacpp
from pyllmrouter.providers.llamacpp import LlamaCppChat, LlamaCppServer
from pyllmrouter.providers.ollama import OllamaChat
from tests.conftest import FakeChat


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(base, "_sleep", recorded.append)
    return recorded


class TestRetries:
    def test_transient_failure_is_retried_transparently(self, sleeps):
        chat = FakeChat(fail_first=(1, TransientLLMError("hiccup")))
        assert chat.chat("q") == "hello world"
        assert chat.attempts == 2
        assert len(sleeps) == 1
        assert 0.5 <= sleeps[0] < 0.75  # backoff * 2**0 plus jitter up to backoff/2
        assert [m["role"] for m in chat.get_history()] == ["user", "assistant"]  # committed exactly once

    def test_backoff_doubles_with_jitter(self, sleeps):
        chat = FakeChat(fail_first=(2, TransientLLMError("hiccup")))
        chat.retry_backoff = 1.0
        chat.chat("q")
        assert 1.0 <= sleeps[0] < 1.5
        assert 2.0 <= sleeps[1] < 2.5

    def test_gives_up_after_max_retries_and_rolls_back(self, sleeps):
        chat = FakeChat(fail_first=(99, TransientLLMError("still down")))
        with pytest.raises(TransientLLMError, match="still down"):
            chat.chat("q")
        assert chat.attempts == 3  # first attempt + 2 retries
        assert len(sleeps) == 2
        assert chat.get_history() == []

    def test_max_retries_zero_disables_retrying(self, sleeps):
        chat = FakeChat(fail_first=(1, TransientLLMError("hiccup")))
        chat.max_retries = 0
        with pytest.raises(TransientLLMError):
            chat.chat("q")
        assert chat.attempts == 1
        assert sleeps == []

    def test_non_transient_errors_are_never_retried(self, sleeps):
        chat = FakeChat(fail_first=(99, LLMError("bad request")))
        with pytest.raises(LLMError, match="bad request"):
            chat.chat("q")
        assert chat.attempts == 1
        assert sleeps == []

    def test_unexpected_exceptions_are_wrapped_not_retried(self, sleeps):
        chat = FakeChat(fail_first=(99, ValueError("weird")))
        with pytest.raises(LLMError, match="weird"):
            chat.chat("q")
        assert chat.attempts == 1

    def test_a_failure_after_output_started_is_never_retried(self, sleeps):
        class MidStream(FakeChat):
            def _stream(self, messages, temperature, max_tokens):
                self.attempts += 1
                yield "partial"
                raise TransientLLMError("dropped")

        chat = MidStream()
        stream = chat.chat_stream("q")
        assert next(stream) == "partial"
        with pytest.raises(TransientLLMError):
            next(stream)
        assert chat.attempts == 1  # a retry would have duplicated text
        assert chat.get_history() == []

    def test_verify_connection_retries_transient_failures(self, sleeps):
        chat = FakeChat(fail_first=(1, TransientLLMError("warming up")))
        assert chat.verify_connection() is True
        assert chat.attempts == 2
        assert chat.get_history() == []

    def test_verify_connection_reports_persistent_failure(self, sleeps):
        assert FakeChat(fail_first=(99, TransientLLMError("down"))).verify_connection() is False


class TestValidation:
    @pytest.mark.parametrize("message", ["", "   ", "\n\t", None, 5, b"bytes", ["x"]])
    def test_message_must_be_non_empty_text(self, message):
        chat = FakeChat()
        with pytest.raises(InvalidRequestError, match="non-empty string"):
            chat.chat(message)
        assert chat.attempts == 0
        assert chat.get_history() == []

    @pytest.mark.parametrize("temperature", [float("nan"), float("inf"), "hot", True])
    def test_temperature_must_be_a_finite_number(self, temperature):
        with pytest.raises(InvalidRequestError, match="temperature"):
            FakeChat().chat("q", temperature=temperature)

    @pytest.mark.parametrize("max_tokens", [0, -5, 1.5, "10", True])
    def test_max_tokens_must_be_a_positive_integer(self, max_tokens):
        with pytest.raises(InvalidRequestError, match="max_tokens"):
            FakeChat().chat("q", max_tokens=max_tokens)

    def test_valid_edge_values_pass(self):
        chat = FakeChat()
        assert chat.chat("q", temperature=None, max_tokens=1) == "hello world"
        assert chat.chat("q", temperature=0, max_tokens=10**6) == "hello world"
        assert chat.chat("q", temperature=2) == "hello world"

    def test_invalid_request_is_value_error_and_llm_error(self):
        with pytest.raises(ValueError, match="non-empty"):
            FakeChat().chat("")
        assert issubclass(InvalidRequestError, LLMError)


class TestAiterateSync:
    def test_yields_in_order_on_a_worker_thread(self):
        threads = set()

        def factory(_stop):
            for i in range(3):
                threads.add(threading.current_thread().name)
                yield i

        async def main():
            return [x async for x in aiterate_sync(factory)]

        assert asyncio.run(main()) == [0, 1, 2]
        assert threads == {"pyllmrouter-async-bridge"}

    def test_factory_and_iterator_errors_propagate(self):
        def broken_factory(_stop):
            raise ValueError("no iterator")

        def broken_iterator(_stop):
            yield 1
            raise KeyError("mid-stream")

        async def collect(factory):
            return [x async for x in aiterate_sync(factory)]

        with pytest.raises(ValueError, match="no iterator"):
            asyncio.run(collect(broken_factory))
        with pytest.raises(KeyError, match="mid-stream"):
            asyncio.run(collect(broken_iterator))

    def test_aclose_runs_the_iterators_finally_before_returning(self):
        cleaned = threading.Event()

        def factory(_stop):
            try:
                yield from range(10_000)
            finally:
                cleaned.set()

        async def main():
            agen = aiterate_sync(factory)
            await anext(agen)
            await agen.aclose()
            return cleaned.is_set()  # no sleeping/polling: aclose waited for the worker

        assert asyncio.run(main()) is True

    def test_the_factory_receives_the_cancellation_event(self):
        seen = {}

        def factory(stop):
            seen["stop"] = stop
            yield from range(100)

        async def main():
            agen = aiterate_sync(factory)
            await anext(agen)
            await agen.aclose()

        asyncio.run(main())
        assert seen["stop"].is_set()

    def test_a_closed_loop_does_not_crash_the_worker(self):
        finished = threading.Event()

        def factory(_stop):
            try:
                for i in range(50):
                    yield i
                    threading.Event().wait(0.01)
            finally:
                finished.set()

        async def main():
            agen = aiterate_sync(factory)
            await anext(agen)
            return agen

        asyncio.run(main())  # the loop shuts down with the generator unfinished
        assert finished.wait(10)


class TestOllamaTransientMapping:
    def _client(self, monkeypatch, error):
        class Client:
            def __init__(self, **_k): ...

            def chat(self, **_k):
                raise error

        monkeypatch.setattr(ollama, "Client", Client)

    @pytest.mark.parametrize("status", [429, 500, 502, 503])
    def test_busy_statuses_are_transient(self, monkeypatch, status, sleeps):
        self._client(monkeypatch, ollama.ResponseError("overloaded", status))
        with pytest.raises(TransientLLMError, match=f"Ollama HTTP {status}"):
            OllamaChat().chat("q")

    @pytest.mark.parametrize("status", [400, 404])
    def test_client_errors_are_final(self, monkeypatch, status, sleeps):
        self._client(monkeypatch, ollama.ResponseError("model not found", status))
        with pytest.raises(LLMError, match=f"Ollama HTTP {status}") as info:
            OllamaChat().chat("q")
        assert not isinstance(info.value, TransientLLMError)
        assert sleeps == []

    def test_connection_failures_are_transient(self, monkeypatch, sleeps):
        self._client(monkeypatch, ConnectionError("refused"))
        with pytest.raises(TransientLLMError, match="Cannot reach Ollama"):
            OllamaChat(base_url="http://h:1").chat("q")
        assert len(sleeps) == 2  # retried max_retries times


class _Response:
    def __init__(self, status=200, lines=(), body=b""):
        self.status_code, self._lines, self._body = status, list(lines), body

    def iter_lines(self):
        return iter(self._lines)

    def read(self):
        return self._body


class TestLlamaCppTransientMapping:
    def _stream(self, monkeypatch, response=None, error=None):
        @contextmanager
        def stream(*_a, **_k):
            if error:
                raise error
            yield response

        monkeypatch.setattr(llamacpp.httpx, "stream", stream)

    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_busy_statuses_are_transient(self, monkeypatch, status, sleeps):
        self._stream(monkeypatch, _Response(status, body=b"busy"))
        with pytest.raises(TransientLLMError, match=f"HTTP {status}: busy"):
            LlamaCppChat().chat("q")
        assert len(sleeps) == 2

    @pytest.mark.parametrize("status", [400, 401, 404])
    def test_client_errors_are_final(self, monkeypatch, status, sleeps):
        self._stream(monkeypatch, _Response(status, body=b"nope"))
        with pytest.raises(LLMError, match=f"HTTP {status}") as info:
            LlamaCppChat().chat("q")
        assert not isinstance(info.value, TransientLLMError)
        assert sleeps == []

    @pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
    def test_transport_errors_are_transient(self, monkeypatch, error, sleeps):
        self._stream(monkeypatch, error=error)
        with pytest.raises(TransientLLMError, match="Cannot reach llama-server"):
            LlamaCppChat(base_url="http://h:1").chat("q")

    def test_recovers_when_the_server_comes_up_between_attempts(self, monkeypatch, sleeps):
        attempts = []

        @contextmanager
        def stream(*_a, **_k):
            attempts.append(1)
            if len(attempts) == 1:
                raise httpx.ConnectError("refused")
            yield _Response(lines=['data: {"choices":[{"delta":{"content":"up"}}]}', "data: [DONE]"])

        monkeypatch.setattr(llamacpp.httpx, "stream", stream)
        assert LlamaCppChat().chat("q") == "up"
        assert len(attempts) == 2


class TestServerLifecycleIsThreadSafe:
    def test_concurrent_starts_launch_exactly_one_process(self, monkeypatch):
        launched = []

        class Process:
            returncode = None

            def poll(self):
                return None

            def terminate(self):
                self.returncode = 0

            def wait(self, timeout=None):
                return 0

        def fake_popen(*_a, **_k):
            launched.append(1)
            threading.Event().wait(0.05)  # widen the race window
            return Process()

        monkeypatch.setattr(llamacpp, "find_executable", lambda *_a: "/bin/llama-server")
        monkeypatch.setattr(subprocess, "Popen", fake_popen)
        monkeypatch.setattr(llamacpp, "server_health", lambda _url: (True, "ready"))
        server = LlamaCppServer("m.gguf")
        threads = [threading.Thread(target=server.start) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert len(launched) == 1
        server.stop()
        server.stop()  # idempotent, also under repetition
