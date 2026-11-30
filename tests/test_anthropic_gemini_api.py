"""Tests for the Anthropic API and Google GenAI backends (SDK clients replaced by fakes)."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import anthropic
import httpx2 as httpx  # anthropic >= 1.0 is built on httpx2 (a dev-environment dependency)
import pytest
from google import genai
from google.genai import errors as genai_errors

from pyllmrouter.errors import LLMError, ProviderUnavailableError, TransientLLMError
from pyllmrouter.providers import anthropic_api, gemini_api
from pyllmrouter.providers.anthropic_api import AnthropicChat
from pyllmrouter.providers.gemini_api import GeminiChat


class _FakeAnthropic:
    """Minimal stand-in for ``anthropic.Anthropic`` recording the stream() call."""

    instances: list[_FakeAnthropic]

    def __init__(self, api_key=None, *, chunks=("Hel", "lo"), stop_reason="end_turn", error=None):
        self.api_key = api_key
        self.chunks, self.stop_reason, self.error = chunks, stop_reason, error
        self.calls = []
        self.messages = SimpleNamespace(stream=lambda **kw: self._stream("messages", kw))
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: self._stream("beta", kw)))

    @contextmanager
    def _stream(self, api, kwargs):
        self.calls.append((api, kwargs))
        if self.error:
            raise self.error
        stream = SimpleNamespace(
            text_stream=iter(self.chunks),
            get_final_message=lambda: SimpleNamespace(stop_reason=self.stop_reason),
        )
        yield stream


@pytest.fixture
def fake_anthropic(monkeypatch):
    holder = SimpleNamespace(client=None, kwargs={}, client_kwargs=None)

    def factory(api_key=None, **client_kwargs):
        holder.client_kwargs = client_kwargs
        holder.client = _FakeAnthropic(api_key, **holder.kwargs)
        return holder.client

    monkeypatch.setattr(anthropic, "Anthropic", factory)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    return holder


class TestAnthropic:
    def test_requires_api_key(self):
        with pytest.raises(ProviderUnavailableError, match="ANTHROPIC_API_KEY"):
            AnthropicChat()

    def test_legacy_claude_token_variable(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_TOKEN", "legacy")
        assert AnthropicChat().api_key == "legacy"

    def test_check_available_states(self, monkeypatch):
        assert AnthropicChat.check_available().available is False
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        assert AnthropicChat.check_available().available is True
        monkeypatch.setattr(anthropic_api, "module_available", lambda _m: False)
        assert "not installed" in AnthropicChat.check_available().detail

    def test_model_resolution(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        assert AnthropicChat().model == "claude-opus-5-5"
        monkeypatch.setenv("CLAUDE_MODEL", "claude-sonnet-5-5")
        assert AnthropicChat().model == "claude-sonnet-5-5"
        assert AnthropicChat("claude-haiku-5-5").model == "claude-haiku-5-5"

    def test_streams_and_never_sends_temperature(self, fake_anthropic):
        chat = AnthropicChat("claude-sonnet-4-6")
        chat.set_system_message("be brief")
        assert list(chat.chat_stream("hi", temperature=0.9, max_tokens=64)) == ["Hel", "lo"]
        api, kwargs = fake_anthropic.client.calls[0]
        assert api == "messages"
        assert kwargs == {
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "system": "be brief",
            "messages": [{"role": "user", "content": "hi"}],
        }
        assert fake_anthropic.client.api_key == "sk-test"

    def test_client_has_an_explicit_timeout(self, fake_anthropic):
        AnthropicChat("claude-sonnet-4-6").chat("hi")
        assert fake_anthropic.client_kwargs == {"timeout": 600.0}

    def test_default_max_tokens_and_no_system(self, fake_anthropic):
        AnthropicChat("claude-sonnet-4-6").chat("hi")
        kwargs = fake_anthropic.client.calls[0][1]
        assert kwargs["max_tokens"] == 16000
        assert "system" not in kwargs

    def test_refusal_fallback_enabled_for_supported_models(self, fake_anthropic):
        AnthropicChat("claude-opus-5-5").chat("hi")
        api, kwargs = fake_anthropic.client.calls[0]
        assert api == "beta"
        assert kwargs["betas"] == ["server-side-fallback-2026-07-01"]
        assert kwargs["fallbacks"] == "default"

    def test_refusal_fallback_can_be_disabled(self, fake_anthropic):
        AnthropicChat("claude-opus-5-5", fallbacks=False).chat("hi")
        assert fake_anthropic.client.calls[0][0] == "messages"

    def test_refusal_stop_reason_raises(self, fake_anthropic):
        fake_anthropic.kwargs = {"stop_reason": "refusal"}
        chat = AnthropicChat("claude-sonnet-4-6")
        with pytest.raises(LLMError, match="declined"):
            chat.chat("hi")
        assert chat.conversation_history == []

    def test_truncation_is_logged(self, fake_anthropic, caplog):
        fake_anthropic.kwargs = {"stop_reason": "max_tokens"}
        assert AnthropicChat("claude-sonnet-4-6").chat("hi", max_tokens=5) == "Hello"
        assert "truncated" in caplog.text

    def test_api_status_error_is_normalised(self, fake_anthropic):
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        response = httpx.Response(400, request=request, json={"error": {"message": "low credit balance"}})
        fake_anthropic.kwargs = {"error": anthropic.BadRequestError("low credit balance", response=response, body=None)}
        with pytest.raises(LLMError, match=r"Anthropic API error 400: low credit balance"):
            AnthropicChat("claude-sonnet-4-6").chat("hi")

    def test_connection_error_is_normalised(self, fake_anthropic):
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        fake_anthropic.kwargs = {"error": anthropic.APIConnectionError(request=request)}
        with pytest.raises(LLMError, match="Cannot reach the Anthropic API"):
            AnthropicChat("claude-sonnet-4-6").chat("hi")

    def test_missing_sdk_is_reported(self, fake_anthropic, monkeypatch):
        monkeypatch.setattr(anthropic_api, "require_module", _raise_unavailable)
        with pytest.raises(ProviderUnavailableError):
            AnthropicChat("claude-sonnet-4-6").chat("hi")


def _raise_unavailable(*_args):
    raise ProviderUnavailableError("sdk missing")


class _FakeGenai:
    def __init__(self, api_key=None, chunks=("Bon", "jour"), error=None):
        self.api_key = api_key
        self.calls = []
        self._chunks = chunks
        self._error = error
        self.models = SimpleNamespace(generate_content_stream=self._generate)

    def _generate(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return iter(SimpleNamespace(text=c) for c in self._chunks)


@pytest.fixture
def fake_genai(monkeypatch):
    holder = SimpleNamespace(client=None, chunks=("Bon", "jour"), error=None, http_options=None, attempts=0)

    def factory(api_key=None, http_options=None):
        holder.http_options = http_options
        holder.attempts += 1
        holder.client = _FakeGenai(api_key, holder.chunks, holder.error)
        return holder.client

    monkeypatch.setattr(genai, "Client", factory)
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    return holder


class TestGemini:
    def test_requires_api_key(self):
        with pytest.raises(ProviderUnavailableError, match="GEMINI_API_KEY"):
            GeminiChat()

    def test_google_api_key_alias(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "alias")
        assert GeminiChat().api_key == "alias"

    def test_check_available_states(self, monkeypatch):
        assert GeminiChat.check_available().available is False
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        assert GeminiChat.check_available().available is True
        monkeypatch.setattr(gemini_api, "module_available", lambda _m: False)
        assert "not installed" in GeminiChat.check_available().detail

    def test_model_resolution(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        assert GeminiChat().model == "gemini-3.5-flash"
        monkeypatch.setenv("GEMINI_MODEL", "gemini-x")
        assert GeminiChat().model == "gemini-x"

    def test_streams_with_roles_and_config(self, fake_genai):
        chat = GeminiChat("gemini-test")
        chat.set_system_message("be brief")
        chat.conversation_history += [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
        ]
        assert list(chat.chat_stream("q2", temperature=0.3, max_tokens=99)) == ["Bon", "jour"]
        call = fake_genai.client.calls[0]
        assert fake_genai.client.api_key == "g-test"
        assert call["model"] == "gemini-test"
        assert [(c.role, c.parts[0].text) for c in call["contents"]] == [
            ("user", "q1"),
            ("model", "a1"),
            ("user", "q2"),
        ]
        config = call["config"]
        assert config.system_instruction == "be brief"
        assert config.temperature == 0.3
        assert config.max_output_tokens == 99

    def test_no_system_instruction_when_unset(self, fake_genai):
        GeminiChat("m").chat("hi", temperature=None)
        config = fake_genai.client.calls[0]["config"]
        assert config.system_instruction is None
        assert config.temperature is None

    def test_empty_chunks_are_dropped_and_blocked_reply_errors(self, fake_genai):
        fake_genai.chunks = ("", None)
        with pytest.raises(LLMError, match="empty response"):
            GeminiChat("m").chat("hi")

    def test_client_has_an_explicit_timeout(self, fake_genai):
        GeminiChat("m").chat("hi")
        assert fake_genai.http_options.timeout == 600_000  # milliseconds

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_busy_statuses_are_transient_and_retried(self, fake_genai, status):
        fake_genai.error = genai_errors.APIError(status, {"error": {"message": "overloaded"}})
        chat = GeminiChat("m")
        with pytest.raises(TransientLLMError, match=f"Gemini API error {status}: overloaded"):
            chat.chat("hi")
        assert fake_genai.attempts == 3  # first attempt + max_retries (2): the client is rebuilt per attempt
        assert chat.get_history() == []

    @pytest.mark.parametrize("status", [400, 401, 403, 404])
    def test_client_errors_are_not_retried(self, fake_genai, status):
        fake_genai.error = genai_errors.APIError(status, {"error": {"message": "nope"}})
        with pytest.raises(LLMError, match=f"Gemini API error {status}") as info:
            GeminiChat("m").chat("hi")
        assert not isinstance(info.value, TransientLLMError)
        assert fake_genai.attempts == 1  # never retried

    def test_missing_sdk_is_reported(self, fake_genai, monkeypatch):
        monkeypatch.setattr(gemini_api, "require_module", _raise_unavailable)
        with pytest.raises(ProviderUnavailableError):
            GeminiChat("m").chat("hi")
