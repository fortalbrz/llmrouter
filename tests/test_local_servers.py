"""Tests for the Ollama and llama.cpp backends (HTTP/SDK replaced by fakes)."""

from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import ollama
import pytest

from pyllmrouter.errors import LLMError, ProviderUnavailableError
from pyllmrouter.providers import llamacpp, ollama as ollama_module
from pyllmrouter.providers.llamacpp import LlamaCppChat, LlamaCppServer
from pyllmrouter.providers.ollama import OllamaChat


def _http_error(*_a, **_k):
    raise httpx.ConnectError("refused")


class TestOllama:
    def test_server_url_resolution(self, monkeypatch):
        assert ollama_module.ollama_server_url() == "http://localhost:11434"
        monkeypatch.setenv("OLLAMA_HOST", "box:9999/")
        assert ollama_module.ollama_server_url() == "http://box:9999"
        monkeypatch.setenv("OLLAMA_SERVER", "http://other:1")
        assert ollama_module.ollama_server_url() == "http://other:1"  # OLLAMA_SERVER wins

    def test_model_and_url_defaults(self, monkeypatch):
        chat = OllamaChat()
        assert (chat.model, chat.base_url) == ("qwen3:8b", "http://localhost:11434")
        monkeypatch.setenv("OLLAMA_MODEL", "llama3")
        assert OllamaChat().model == "llama3"
        assert OllamaChat("x", "http://h:1/").base_url == "http://h:1"

    def test_model_trailing_whitespace_is_stripped(self):
        assert OllamaChat("qwen3.5:9b-q4_K_M ").model == "qwen3.5:9b-q4_K_M"

    def test_check_available_reachable(self, monkeypatch):
        monkeypatch.setattr(
            ollama_module.httpx,
            "get",
            lambda *a, **k: httpx.Response(200, json={"models": [{}, {}]}, request=httpx.Request("GET", a[0])),
        )
        status = OllamaChat.check_available()
        assert status.available is True
        assert "2 model(s)" in status.detail

    def test_check_available_unreachable(self, monkeypatch):
        monkeypatch.setattr(ollama_module.httpx, "get", _http_error)
        status = OllamaChat.check_available()
        assert status.available is False
        assert "not reachable" in status.detail

    def test_check_available_http_error_status(self, monkeypatch):
        monkeypatch.setattr(
            ollama_module.httpx, "get", lambda *a, **k: httpx.Response(500, request=httpx.Request("GET", a[0]))
        )
        assert OllamaChat.check_available().available is False

    def test_check_available_without_package(self, monkeypatch):
        monkeypatch.setattr(ollama_module, "module_available", lambda _m: False)
        assert "not installed" in OllamaChat.check_available().detail

    def test_verify_connection(self, monkeypatch):
        class Client:
            def __init__(self, host, timeout):
                self.host = host

            def list(self):
                return {}

        monkeypatch.setattr(ollama, "Client", Client)
        assert OllamaChat().verify_connection() is True

        class Broken(Client):
            def list(self):
                raise ConnectionError

        monkeypatch.setattr(ollama, "Client", Broken)
        assert OllamaChat().verify_connection() is False

    def test_streaming_maps_options_and_messages(self, monkeypatch):
        seen = {}

        class Client:
            def __init__(self, host, timeout):
                seen.update(host=host, timeout=timeout)

            def chat(self, **kwargs):
                seen["chat"] = kwargs
                return iter(SimpleNamespace(message=SimpleNamespace(content=c)) for c in ("a", None, "b"))

        monkeypatch.setattr(ollama, "Client", Client)
        chat = OllamaChat("m", "http://h:1", timeout=5)
        chat.set_system_message("sys")
        assert list(chat.chat_stream("hi", temperature=0.1, max_tokens=33)) == [
            "a",
            "b",
        ]  # empty chunks are dropped by BaseChat
        assert seen["host"] == "http://h:1"
        assert seen["timeout"] == 5
        assert seen["chat"]["model"] == "m"
        assert seen["chat"]["stream"] is True
        assert seen["chat"]["options"] == {"temperature": 0.1, "num_predict": 33}
        assert seen["chat"]["messages"][0] == {"role": "system", "content": "sys"}

    def test_options_omitted_when_unset(self, monkeypatch):
        seen = {}

        class Client:
            def __init__(self, **_k): ...

            def chat(self, **kwargs):
                seen.update(kwargs)
                return iter([SimpleNamespace(message=SimpleNamespace(content="x"))])

        monkeypatch.setattr(ollama, "Client", Client)
        OllamaChat().chat("hi", temperature=None)
        assert seen["options"] == {}

    def test_connection_failure_is_an_llm_error(self, monkeypatch):
        class Client:
            def __init__(self, **_k): ...

            def chat(self, **_k):
                raise ConnectionError("down")

        monkeypatch.setattr(ollama, "Client", Client)
        chat = OllamaChat()
        with pytest.raises(LLMError, match="down"):
            chat.chat("hi")
        assert chat.conversation_history == []

    def test_missing_package_is_reported(self, monkeypatch):
        def missing(*_a):
            raise ProviderUnavailableError("ollama missing")

        monkeypatch.setattr(ollama_module, "require_module", missing)
        with pytest.raises(ProviderUnavailableError):
            OllamaChat().chat("hi")
        assert OllamaChat().verify_connection() is False


def _sse(*payloads: object) -> list[str]:
    lines = []
    for payload in payloads:
        lines += [f"data: {payload if isinstance(payload, str) else json.dumps(payload)}", ""]
    return lines


class _FakeResponse:
    def __init__(self, lines=(), status=200, body=b""):
        self.status_code, self._lines, self._body = status, list(lines), body

    def iter_lines(self):
        return iter(self._lines)

    def read(self):
        return self._body


@pytest.fixture
def fake_stream(monkeypatch):
    holder = SimpleNamespace(response=_FakeResponse(), calls=[])

    @contextmanager
    def stream(method, url, **kwargs):
        holder.calls.append((method, url, kwargs))
        yield holder.response

    monkeypatch.setattr(llamacpp.httpx, "stream", stream)
    return holder


def _delta(text):
    return {"choices": [{"delta": {"content": text}}]}


class TestLlamaCppChat:
    def test_server_url_resolution(self, monkeypatch):
        assert llamacpp.llamacpp_server_url() == "http://localhost:8080"
        monkeypatch.setenv("LLAMACPP_SERVER", "gpu-box:8081/")
        assert llamacpp.llamacpp_server_url() == "http://gpu-box:8081"
        assert LlamaCppChat().base_url == "http://gpu-box:8081"
        assert LlamaCppChat(base_url="http://x:1/").base_url == "http://x:1"

    def test_streams_sse_chunks(self, fake_stream):
        fake_stream.response = _FakeResponse(
            _sse(_delta("Hel"), _delta("lo"), {"choices": [{"delta": {}}]}, {"choices": []}, "[DONE]", _delta("never"))
        )
        chat = LlamaCppChat(base_url="http://h:1", chat_template_kwargs={"enable_thinking": False})
        chat.set_system_message("sys")
        assert list(chat.chat_stream("hi", temperature=0.4, max_tokens=12)) == [
            "Hel",
            "lo",
        ]  # "[DONE]" ends the stream; later data is ignored
        method, url, kwargs = fake_stream.calls[0]
        assert (method, url) == ("POST", "http://h:1/v1/chat/completions")
        payload = kwargs["json"]
        assert payload["stream"] is True
        assert payload["temperature"] == 0.4
        assert payload["max_tokens"] == 12
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["messages"][0] == {"role": "system", "content": "sys"}

    def test_optional_payload_fields_omitted(self, fake_stream):
        fake_stream.response = _FakeResponse(_sse(_delta("x"), "[DONE]"))
        LlamaCppChat().chat("hi", temperature=None)
        payload = fake_stream.calls[0][2]["json"]
        assert not {"temperature", "max_tokens", "chat_template_kwargs"} & payload.keys()

    def test_malformed_and_non_data_lines_are_skipped(self, fake_stream):
        fake_stream.response = _FakeResponse([": keep-alive", "event: x", "data: {not json", *_sse(_delta("ok"))])
        assert LlamaCppChat().chat("hi") == "ok"

    def test_bearer_header_when_api_key_set(self, fake_stream, monkeypatch):
        monkeypatch.setenv("LLAMACPP_API_KEY", "secret")
        fake_stream.response = _FakeResponse(_sse(_delta("x")))
        LlamaCppChat().chat("hi")
        assert fake_stream.calls[0][2]["headers"] == {"Authorization": "Bearer secret"}

    def test_http_error_reports_body(self, fake_stream):
        fake_stream.response = _FakeResponse(status=500, body=b"model not loaded")
        chat = LlamaCppChat()
        with pytest.raises(LLMError, match=r"HTTP 500: model not loaded"):
            chat.chat("hi")
        assert chat.conversation_history == []


class TestLlamaCppHealth:
    def _get(self, monkeypatch, status):
        monkeypatch.setattr(
            llamacpp.httpx, "get", lambda url, **k: httpx.Response(status, request=httpx.Request("GET", url))
        )

    def test_ready(self, monkeypatch):
        self._get(monkeypatch, 200)
        status = LlamaCppChat.check_available()
        assert status.available is True
        assert LlamaCppChat().verify_connection() is True

    def test_loading(self, monkeypatch):
        self._get(monkeypatch, 503)
        status = LlamaCppChat.check_available()
        assert status.available is False
        assert "loading" in status.detail

    def test_other_status(self, monkeypatch):
        self._get(monkeypatch, 401)
        assert "HTTP 401" in LlamaCppChat.check_available().detail

    def test_unreachable(self, monkeypatch):
        monkeypatch.setattr(llamacpp.httpx, "get", _http_error)
        assert "not reachable" in LlamaCppChat.check_available().detail
        assert LlamaCppChat().verify_connection() is False


class _FakeProcess:
    def __init__(self, exit_code=None):
        self.returncode = exit_code
        self.terminated = self.killed = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class TestLlamaCppServer:
    def test_command_has_jinja_by_default(self, monkeypatch):
        monkeypatch.setattr(llamacpp, "find_executable", lambda *_a: "/bin/llama-server")
        cmd = LlamaCppServer("m.gguf", port=9000, extra_args=("-c", "4096")).command()
        assert cmd == [
            "/bin/llama-server",
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "-m",
            "m.gguf",
            "--jinja",
            "-c",
            "4096",
        ]

    def test_jinja_can_be_disabled_and_model_omitted(self, monkeypatch):
        monkeypatch.setattr(llamacpp, "find_executable", lambda *_a: "/bin/llama-server")
        cmd = LlamaCppServer(jinja=False, extra_args=("-hf", "org/repo")).command()
        assert "--jinja" not in cmd
        assert "-m" not in cmd
        assert cmd[-2:] == ["-hf", "org/repo"]

    def test_missing_executable(self, monkeypatch):
        monkeypatch.setattr(llamacpp, "find_executable", lambda *_a: None)
        with pytest.raises(ProviderUnavailableError, match="llama-server not found"):
            LlamaCppServer("m.gguf").command()

    def test_base_url(self):
        assert LlamaCppServer(host="0.0.0.0", port=1234).base_url == "http://0.0.0.0:1234"

    def _patch_popen(self, monkeypatch, process):
        monkeypatch.setattr(llamacpp, "find_executable", lambda *_a: "/bin/llama-server")
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: process)

    def test_context_manager_starts_and_stops(self, monkeypatch):
        process = _FakeProcess()
        self._patch_popen(monkeypatch, process)
        monkeypatch.setattr(llamacpp, "server_health", lambda _url: (True, "ready"))
        with LlamaCppServer("m.gguf") as server:
            assert server.start() is server  # idempotent
            assert not process.terminated
        assert process.terminated

    def test_waits_until_ready(self, monkeypatch):
        process = _FakeProcess()
        self._patch_popen(monkeypatch, process)
        answers = iter([(False, "loading"), (False, "loading"), (True, "ready")])
        monkeypatch.setattr(llamacpp, "server_health", lambda _url: next(answers))
        monkeypatch.setattr(llamacpp.time, "sleep", lambda _s: None)
        LlamaCppServer("m.gguf").start().stop()

    def test_early_exit_is_reported(self, monkeypatch):
        self._patch_popen(monkeypatch, _FakeProcess(exit_code=3))
        with pytest.raises(LLMError, match="exited early with status 3"):
            LlamaCppServer("m.gguf").start()

    def test_startup_timeout_stops_the_process(self, monkeypatch):
        process = _FakeProcess()
        self._patch_popen(monkeypatch, process)
        monkeypatch.setattr(llamacpp, "server_health", lambda _url: (False, "loading"))
        monkeypatch.setattr(llamacpp.time, "sleep", lambda _s: None)
        with pytest.raises(LLMError, match="not ready"):
            LlamaCppServer("m.gguf", startup_timeout=0).start()
        assert process.terminated

    def test_stop_is_a_noop_when_not_running(self):
        LlamaCppServer("m.gguf").stop()

    def test_stop_kills_a_stubborn_process(self, monkeypatch):
        class Stubborn(_FakeProcess):
            def wait(self, timeout=None):
                if timeout is not None and not self.killed:
                    raise subprocess.TimeoutExpired("llama-server", timeout)
                return self.returncode

            def terminate(self):
                self.terminated = True  # ignores SIGTERM: stays alive

        process = Stubborn()
        self._patch_popen(monkeypatch, process)
        monkeypatch.setattr(llamacpp, "server_health", lambda _url: (True, "ready"))
        server = LlamaCppServer("m.gguf").start()
        server.stop()
        assert process.killed
