"""Tests for the two Claude Agent SDK tiers (SDK replaced by fakes, no network, no CLI)."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import claude_agent_sdk
import pytest
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock
from claude_agent_sdk.types import StreamEvent

from pyllmrouter.errors import LLMError, ProviderUnavailableError
from pyllmrouter.providers import claude_agent
from pyllmrouter.providers.claude_agent import ClaudeAgentLoginChat, ClaudeAgentTokenChat


def _delta(text: str) -> StreamEvent:
    return StreamEvent(
        uuid="u",
        session_id="s",
        event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
    )


def _assistant(text: str) -> AssistantMessage:
    return AssistantMessage(content=[TextBlock(text=text)], model="m")


def _result(*, is_error: bool = False, result: str | None = None) -> ResultMessage:
    return ResultMessage(
        subtype="error" if is_error else "success",
        duration_ms=1,
        duration_api_ms=1,
        is_error=is_error,
        num_turns=1,
        session_id="s",
        result=result,
    )


@pytest.fixture
def fake_query(monkeypatch):
    """Replace ``claude_agent_sdk.query``; yields a holder with ``messages`` and ``options``."""
    holder = SimpleNamespace(messages=[], options=None, prompt=None)

    async def query(*, prompt, options=None, transport=None):
        holder.prompt, holder.options = prompt, options
        for message in holder.messages:
            yield message

    monkeypatch.setattr(claude_agent_sdk, "query", query)
    return holder


class TestTokenTier:
    def test_requires_token(self):
        with pytest.raises(ProviderUnavailableError, match="CLAUDE_CODE_OAUTH_TOKEN"):
            ClaudeAgentTokenChat()

    def test_check_available_states(self, monkeypatch):
        assert ClaudeAgentTokenChat.check_available().available is False
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        assert ClaudeAgentTokenChat.check_available().available is True
        monkeypatch.setattr(claude_agent, "module_available", lambda _m: False)
        status = ClaudeAgentTokenChat.check_available()
        assert status.available is False
        assert "claude-agent-sdk" in status.detail

    def test_credential_env_passes_token_and_blanks_api_keys(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        env = ClaudeAgentTokenChat()._credential_env()
        assert env == {"ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": "", "CLAUDE_CODE_OAUTH_TOKEN": "tok"}

    def test_default_model_is_the_cli_default(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        assert ClaudeAgentTokenChat().model == ""
        monkeypatch.setenv("CLAUDE_MODEL", "sonnet")
        assert ClaudeAgentTokenChat().model == "sonnet"


class TestStreaming:
    def test_streams_text_deltas_and_configures_plain_chat(self, monkeypatch, fake_query):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        fake_query.messages = [_delta("Hel"), _delta("lo"), _assistant("Hello"), _result()]
        chat = ClaudeAgentTokenChat("sonnet")
        chat.set_system_message("be brief")

        assert list(chat.chat_stream("hi", temperature=0.2, max_tokens=5)) == ["Hel", "lo"]  # no double-yield

        options = fake_query.options
        assert fake_query.prompt == "hi"
        assert options.system_prompt == "be brief"
        assert options.tools == []  # plain chat, no Read/Bash/...
        assert options.max_turns == 1
        assert options.setting_sources == []
        assert options.include_partial_messages is True
        assert options.model == "sonnet"
        assert options.env["CLAUDE_CODE_OAUTH_TOKEN"] == "tok"
        assert chat.get_history()[-1] == {"role": "assistant", "content": "Hello"}

    def test_falls_back_to_assistant_message_without_deltas(self, monkeypatch, fake_query):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        fake_query.messages = [_assistant("whole reply"), _result()]
        assert ClaudeAgentTokenChat().chat("hi") == "whole reply"

    def test_other_delta_types_are_ignored(self, monkeypatch, fake_query):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        thinking = StreamEvent(
            uuid="u",
            session_id="s",
            event={"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hmm"}},
        )
        other = StreamEvent(uuid="u", session_id="s", event={"type": "message_start"})
        fake_query.messages = [thinking, other, _delta("ok"), _result()]
        assert ClaudeAgentTokenChat().chat("hi") == "ok"

    def test_error_result_raises_llm_error(self, monkeypatch, fake_query):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        fake_query.messages = [_result(is_error=True, result="Invalid API key")]
        chat = ClaudeAgentTokenChat()
        with pytest.raises(LLMError, match="Invalid API key"):
            chat.chat("hi")
        assert chat.conversation_history == []

    def test_multi_turn_prompt_is_a_transcript(self, monkeypatch, fake_query):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        fake_query.messages = [_delta("one"), _result()]
        chat = ClaudeAgentTokenChat()
        chat.chat("first")
        chat.chat("second")
        assert "<assistant>\none\n</assistant>" in fake_query.prompt
        assert "<user>\nsecond\n</user>" in fake_query.prompt

    def test_missing_sdk_is_reported(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
        monkeypatch.setattr(claude_agent, "require_module", _raise_unavailable)
        with pytest.raises(ProviderUnavailableError):
            ClaudeAgentTokenChat().chat("hi")


def _raise_unavailable(*_args):
    raise ProviderUnavailableError("claude_agent_sdk missing")


class TestLoginTier:
    def test_credential_env_blanks_everything(self):
        assert ClaudeAgentLoginChat()._credential_env() == {
            "CLAUDE_CODE_OAUTH_TOKEN": "",
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_AUTH_TOKEN": "",
        }

    def test_check_available_logged_in(self, monkeypatch):
        monkeypatch.setattr(claude_agent, "claude_login_status", lambda: (True, "logged in"))
        status = ClaudeAgentLoginChat.check_available()
        assert (status.available, status.detail) == (True, "logged in")

    def test_check_available_not_logged_in(self, monkeypatch):
        monkeypatch.setattr(claude_agent, "claude_login_status", lambda: (False, "nope"))
        assert ClaudeAgentLoginChat.check_available().available is False

    def test_check_available_without_sdk(self, monkeypatch):
        monkeypatch.setattr(claude_agent, "module_available", lambda _m: False)
        assert "not installed" in ClaudeAgentLoginChat.check_available().detail

    def test_streams_with_blanked_credentials(self, fake_query):
        fake_query.messages = [_delta("hi"), _result()]
        assert ClaudeAgentLoginChat().chat("x") == "hi"
        assert fake_query.options.env["CLAUDE_CODE_OAUTH_TOKEN"] == ""


class TestLoginStatus:
    def _run(self, monkeypatch, *, stdout="", error=None):
        captured = {}

        def fake_run(cmd, **kwargs):
            captured.update(cmd=cmd, **kwargs)
            if error:
                raise error
            return SimpleNamespace(stdout=stdout, returncode=0)

        monkeypatch.setattr(claude_agent, "_claude_cli", lambda: "/bin/claude")
        monkeypatch.setattr(subprocess, "run", fake_run)
        return captured

    def test_logged_in_via_cli_with_credentials_blanked(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "should-be-hidden")
        captured = self._run(monkeypatch, stdout=json.dumps({"loggedIn": True, "authMethod": "claude.ai"}))
        ok, detail = claude_agent.claude_login_status()
        assert ok is True
        assert "claude.ai" in detail
        assert captured["cmd"] == ["/bin/claude", "auth", "status"]
        assert captured["env"]["ANTHROPIC_API_KEY"] == ""

    def test_not_logged_in(self, monkeypatch):
        self._run(monkeypatch, stdout=json.dumps({"loggedIn": False}))
        ok, detail = claude_agent.claude_login_status()
        assert ok is False
        assert "claude auth login" in detail

    def test_cli_failure_falls_back_to_credentials_file(self, monkeypatch, tmp_path):
        self._run(monkeypatch, error=OSError("cannot run"))
        assert claude_agent.claude_login_status()[0] is False
        creds = tmp_path / "home" / ".claude"
        creds.mkdir()
        (creds / ".credentials.json").write_text("{}")
        assert claude_agent.claude_login_status()[0] is True

    def test_bad_json_is_treated_as_cli_failure(self, monkeypatch):
        self._run(monkeypatch, stdout="not json")
        assert claude_agent.claude_login_status()[0] is False

    def test_no_cli_and_no_credentials(self, monkeypatch):
        monkeypatch.setattr(claude_agent, "_claude_cli", lambda: None)
        ok, detail = claude_agent.claude_login_status()
        assert ok is False
        assert "no claude CLI login" in detail


class TestCliLookup:
    def test_prefers_path_executable(self, monkeypatch):
        monkeypatch.setattr(claude_agent, "find_executable", lambda *_a: "/usr/bin/claude")
        assert claude_agent._claude_cli() == "/usr/bin/claude"

    def test_falls_back_to_sdk_bundled_binary(self, monkeypatch, tmp_path):
        bundled = tmp_path / "_bundled"
        bundled.mkdir()
        (bundled / "claude").write_text("")
        monkeypatch.setattr(claude_agent, "find_executable", lambda *_a: None)
        monkeypatch.setattr(claude_agent_sdk, "__file__", str(tmp_path / "__init__.py"))
        assert claude_agent._claude_cli() == str(bundled / "claude")

    def test_none_when_nothing_found(self, monkeypatch, tmp_path):
        monkeypatch.setattr(claude_agent, "find_executable", lambda *_a: None)
        monkeypatch.setattr(claude_agent_sdk, "__file__", str(tmp_path / "__init__.py"))
        assert claude_agent._claude_cli() is None

    def test_none_when_sdk_missing(self, monkeypatch):
        monkeypatch.setattr(claude_agent, "find_executable", lambda *_a: None)
        monkeypatch.setattr(claude_agent, "module_available", lambda _m: False)
        assert claude_agent._claude_cli() is None
