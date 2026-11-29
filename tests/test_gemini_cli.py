"""Tests for the Gemini CLI subprocess backend, using real child processes (python -c)."""

from __future__ import annotations

import sys

import pytest

from llmrouter.errors import LLMError, ProviderUnavailableError
from llmrouter.providers import gemini_cli
from llmrouter.providers.gemini_cli import GeminiCliChat

# Byte-exact UTF-8 echo, like the real (Node) CLI; avoids the Windows locale codec and CRLF translation.
ECHO_UPPER = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read().decode('utf-8').upper().encode('utf-8'))"


@pytest.fixture
def with_cli(monkeypatch):
    """Pretend the gemini executable exists (the real argv is replaced per test)."""
    monkeypatch.setenv("GEMINI_CLI_PATH", sys.executable)


def _script(monkeypatch, chat: GeminiCliChat, code: str) -> None:
    monkeypatch.setattr(chat, "_command", lambda: [sys.executable, "-c", code])


class TestAvailability:
    def test_cli_missing(self, monkeypatch):
        monkeypatch.setattr(gemini_cli, "find_executable", lambda *_a: None)
        status = GeminiCliChat.check_available()
        assert status.available is False
        assert "not found" in status.detail

    def test_cli_present_but_not_signed_in(self, with_cli):
        status = GeminiCliChat.check_available()
        assert status.available is False
        assert "not signed in" in status.detail

    def test_cli_signed_in(self, with_cli, tmp_path):
        creds = tmp_path / "home" / ".gemini"
        creds.mkdir()
        (creds / "oauth_creds.json").write_text("{}")
        assert GeminiCliChat.check_available().available is True

    def test_gemini_cli_home_override(self, with_cli, tmp_path, monkeypatch):
        alt = tmp_path / "alt"
        (alt / ".gemini").mkdir(parents=True)
        (alt / ".gemini" / "oauth_creds.json").write_text("{}")
        monkeypatch.setenv("GEMINI_CLI_HOME", str(alt))
        assert GeminiCliChat.check_available().available is True


class TestConstruction:
    def test_requires_executable(self, monkeypatch):
        monkeypatch.setattr(gemini_cli, "find_executable", lambda *_a: None)
        with pytest.raises(ProviderUnavailableError, match="Gemini CLI not found"):
            GeminiCliChat()

    def test_invalid_model_name_is_rejected(self, with_cli):
        with pytest.raises(ProviderUnavailableError, match="Invalid Gemini CLI model"):
            GeminiCliChat("gemini-3 & calc")

    def test_command_includes_model_only_when_set(self, with_cli):
        assert GeminiCliChat()._command()[1] == "-p"
        assert "-m" not in GeminiCliChat()._command()
        assert GeminiCliChat("gemini-3.5-flash")._command()[-2:] == ["-m", "gemini-3.5-flash"]

    def test_timeout_from_environment(self, with_cli, monkeypatch):
        monkeypatch.setenv("GEMINI_CLI_TIMEOUT", "42")
        assert GeminiCliChat().timeout == 42.0
        assert GeminiCliChat(timeout=7).timeout == 7.0


class TestStreaming:
    def test_prompt_goes_through_stdin_and_stdout_is_the_reply(self, with_cli, monkeypatch):
        chat = GeminiCliChat()
        _script(monkeypatch, chat, ECHO_UPPER)
        assert chat.chat("héllo wörld") == "HÉLLO WÖRLD"
        assert chat.get_history()[-1]["content"] == "HÉLLO WÖRLD"

    def test_system_prompt_is_prepended_in_a_tag(self, with_cli, monkeypatch):
        chat = GeminiCliChat()
        _script(monkeypatch, chat, ECHO_UPPER)
        chat.set_system_message("be brief")
        reply = chat.chat("q")
        assert reply.startswith("<SYSTEM>\nBE BRIEF\n</SYSTEM>")
        assert reply.endswith("Q")

    def test_output_is_streamed_incrementally(self, with_cli, monkeypatch):
        chat = GeminiCliChat()
        code = "import sys,time; sys.stdout.write('a'); sys.stdout.flush(); time.sleep(0.3); sys.stdout.write('b')"
        _script(monkeypatch, chat, code)
        assert list(chat.chat_stream("x")) == ["a", "b"]

    def test_api_key_variables_are_removed_from_the_child_environment(self, with_cli, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "secret")
        monkeypatch.setenv("GOOGLE_API_KEY", "secret")
        monkeypatch.setenv("KEEP_ME", "yes")
        chat = GeminiCliChat()
        code = "import os; print(os.environ.get('GEMINI_API_KEY'), os.environ.get('GOOGLE_API_KEY'), os.environ.get('KEEP_ME'))"
        _script(monkeypatch, chat, code)
        assert chat.chat("x").strip() == "None None yes"

    def test_nonzero_exit_reports_stderr_tail(self, with_cli, monkeypatch):
        chat = GeminiCliChat()
        _script(monkeypatch, chat, "import sys; sys.stderr.write('please sign in'); sys.exit(41)")
        with pytest.raises(LLMError, match=r"status 41: please sign in"):
            chat.chat("x")
        assert chat.conversation_history == []

    def test_timeout_kills_the_process(self, with_cli, monkeypatch):
        chat = GeminiCliChat(timeout=0.5)
        _script(monkeypatch, chat, "import time; time.sleep(30)")
        with pytest.raises(LLMError, match="timed out"):
            chat.chat("x")

    def test_early_close_kills_the_child(self, with_cli, monkeypatch):
        chat = GeminiCliChat()
        code = "import sys,time\nsys.stdout.write('first'); sys.stdout.flush(); time.sleep(30)"
        _script(monkeypatch, chat, code)
        stream = chat.chat_stream("x")
        assert next(stream) == "first"
        stream.close()  # must not hang for 30 s
        assert chat.conversation_history == []

    def test_empty_output_is_an_error(self, with_cli, monkeypatch):
        chat = GeminiCliChat()
        _script(monkeypatch, chat, "pass")
        with pytest.raises(LLMError, match="empty response"):
            chat.chat("x")

    def test_default_command_uses_headless_flag(self, with_cli):
        cmd = GeminiCliChat()._command()
        assert cmd[0] == gemini_cli._gemini_executable()
        assert cmd[1] == "-p"
