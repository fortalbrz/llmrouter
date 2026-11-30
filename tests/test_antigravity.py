"""Tests for the Antigravity CLI (agy) backend: stream-json assembly, availability, real subprocess."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import pytest

from pyllmrouter._process import CliError
from pyllmrouter.errors import InvalidRequestError, LLMError, ProviderUnavailableError
from pyllmrouter.providers import antigravity_cli
from pyllmrouter.providers.antigravity_cli import AntigravityChat


def step(text: str, state: str, index: int = 3) -> str:
    return json.dumps(
        {
            "event": "step_update",
            "step_update": {"step_index": index, "state": state, "step_type": "agent_response", "text_delta": text},
        }
    )


def result(response: str | None = "", status: str = "SUCCESS", error: str | None = None) -> str:
    body = {"status": status, "response": response}
    if error:
        body["error"] = error
    return json.dumps({"event": "result", "result": body})


INIT = json.dumps({"event": "init", "conversation_id": "c", "init": {"cwd": ".", "tools": []}})


@pytest.fixture
def agy(monkeypatch, tmp_path) -> Path:
    """A fake installed agy: AGY_CLI_PATH points at the Python interpreter."""
    monkeypatch.setenv("AGY_CLI_PATH", sys.executable)
    return tmp_path


@pytest.fixture
def feed(monkeypatch, agy):
    """Replace the process runner: ``feed(lines)`` makes agy "print" those NDJSON lines."""
    holder: dict[str, Any] = {"argv": None, "kwargs": None, "chunks": []}

    def fake_stream_process(argv, **kwargs):
        holder["argv"], holder["kwargs"] = list(argv), kwargs
        return iter(holder["chunks"])

    monkeypatch.setattr(antigravity_cli, "stream_process", fake_stream_process)

    def set_lines(*lines: str, as_chunks: list[str] | None = None) -> dict:
        holder["chunks"] = as_chunks if as_chunks is not None else [line + "\n" for line in lines]
        return holder

    return set_lines


class TestAvailability:
    def test_missing(self, monkeypatch):
        monkeypatch.setattr(antigravity_cli, "find_executable", lambda *_a: None)
        monkeypatch.setattr(antigravity_cli, "_default_install_dirs", list)
        status = AntigravityChat.check_available()
        assert status.available is False
        assert "not found" in status.detail

    def test_found_but_never_run(self, agy):
        status = AntigravityChat.check_available()
        assert status.available is False
        assert "run `agy` once" in status.detail

    def test_found_and_set_up(self, agy):
        (agy / "home" / ".gemini" / "antigravity-cli").mkdir(parents=True)
        status = AntigravityChat.check_available()
        assert status.available is True
        assert "verified on first use" in status.detail

    def _state_dir_with_log(self, tmp_path, text):
        state = tmp_path / "home" / ".gemini" / "antigravity-cli"
        state.mkdir(parents=True)
        (state / "cli.log").write_text(text, encoding="utf-8")

    def test_recent_not_logged_in_complaint_makes_the_probe_negative(self, agy):
        # Real line format observed from agy 1.5.20 when run unauthenticated.
        self._state_dir_with_log(
            agy,
            "I1129 11:45:39 printmode.go:410] Print mode: not authenticated, trying silent auth\n"
            "W1129 11:45:39 cache.go:169] Cache(userInfo): refresh failed: error getting token source: "
            "You are not logged into Antigravity.\n",
        )
        status = AntigravityChat.check_available()
        assert status.available is False
        assert "not signed in" in status.detail

    def test_old_complaint_ages_out_of_the_log_tail(self, agy):
        noise = "".join(f"I1129 11:50:{i % 60:02d} some.go:1] normal line {i}\n" for i in range(400))
        self._state_dir_with_log(agy, "W1129 11:45 x: You are not logged into Antigravity.\n" + noise)
        assert AntigravityChat.check_available().available is True

    def test_unreadable_or_missing_log_is_no_evidence(self, agy):
        (agy / "home" / ".gemini" / "antigravity-cli").mkdir(parents=True)  # no cli.log at all
        assert antigravity_cli.agy_log_reports_not_logged_in() is False
        assert AntigravityChat.check_available().available is True

    def test_default_install_dir_is_searched_when_not_on_path(self, monkeypatch, tmp_path):
        bin_dir = tmp_path / "agy" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "agy.exe").write_text("")
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        monkeypatch.setattr(antigravity_cli, "find_executable", lambda *_a: None)
        assert antigravity_cli.agy_executable() == str(bin_dir / "agy.exe")

    def test_nothing_anywhere(self, monkeypatch):
        monkeypatch.setattr(antigravity_cli, "find_executable", lambda *_a: None)
        assert antigravity_cli.agy_executable() is None

    def test_posix_install_dir(self, monkeypatch, tmp_path):
        local_bin = tmp_path / "home" / ".local" / "bin"
        local_bin.mkdir(parents=True)
        (local_bin / "agy").write_text("")
        monkeypatch.setattr(antigravity_cli, "find_executable", lambda *_a: None)
        assert antigravity_cli.agy_executable() == str(local_bin / "agy")


class TestConstruction:
    def test_requires_the_binary_and_explains_how_to_install(self, monkeypatch):
        monkeypatch.setattr(antigravity_cli, "find_executable", lambda *_a: None)
        monkeypatch.setattr(antigravity_cli, "_default_install_dirs", list)
        with pytest.raises(ProviderUnavailableError, match=r"install\.ps1.*install\.sh"):
            AntigravityChat()

    def test_cmd_wrappers_are_rejected(self, monkeypatch):
        monkeypatch.setattr(antigravity_cli, "agy_executable", lambda: r"C:\x\agy.CMD")
        with pytest.raises(ProviderUnavailableError, match="native binary"):
            AntigravityChat()

    def test_invalid_model_and_mode(self, agy):
        with pytest.raises(InvalidRequestError, match="model slug"):
            AntigravityChat("bad model; rm -rf")
        with pytest.raises(InvalidRequestError, match="mode"):
            AntigravityChat(mode="yolo")

    def test_defaults_from_environment(self, agy, monkeypatch):
        monkeypatch.setenv("AGY_CLI_TIMEOUT", "42")
        monkeypatch.setenv("AGY_CLI_MODEL", "gemini-3.8-flash-medium")
        monkeypatch.setenv("AGY_CLI_MODE", "plan")
        chat = AntigravityChat()
        assert chat.timeout == pytest.approx(42.0)
        assert chat.model == "gemini-3.8-flash-medium"
        assert chat.mode == "plan"
        assert AntigravityChat(timeout=7).timeout == pytest.approx(7.0)

    def test_command_shape(self, agy):
        assert AntigravityChat()._command("hi")[1:] == [
            "-p", "hi", "--output-format", "stream-json", "--disable-slash-commands",
        ]  # fmt: skip
        cmd = AntigravityChat("slug-1", mode="auto")._command("hi")
        assert cmd[-4:] == ["--model", "slug-1", "--mode", "auto"]

    def test_slash_commands_are_always_disabled(self, agy):
        assert "--disable-slash-commands" in AntigravityChat("m", mode="plan")._command("/logout")


class TestStreamAssembly:
    def test_active_fragments_stream_and_done_remainder_completes_via_result(self, feed):
        feed(INIT, step("Hel", "ACTIVE"), step("lo ", "ACTIVE"), step("world", "DONE"), result("Hello world\n"))
        chat = AntigravityChat()
        # ACTIVE fragments stream at once; the DONE fragment is held back and the tail comes from result.response
        assert list(chat.chat_stream("q")) == ["Hel", "lo ", "world\n"]
        assert chat.get_history()[-1]["content"] == "Hello world\n"

    def test_done_repeating_the_full_text_is_never_duplicated(self, feed):
        feed(INIT, step("Hel", "ACTIVE"), step("lo", "ACTIVE"), step("Hello", "DONE"), result("Hello"))
        assert AntigravityChat().chat("q") == "Hello"

    def test_done_carrying_only_the_remainder_is_never_lost(self, feed):
        feed(INIT, step("Hel", "ACTIVE"), step("lo", "DONE"), result("Hello"))
        assert AntigravityChat().chat("q") == "Hello"

    def test_single_shot_done_without_active_events(self, feed):
        feed(INIT, step("Short answer", "DONE"), result("Short answer"))
        assert AntigravityChat().chat("q") == "Short answer"

    def test_result_response_supplies_text_when_no_deltas_were_sent(self, feed):
        feed(INIT, result("only in the result"))
        assert AntigravityChat().chat("q") == "only in the result"

    def test_other_events_and_steps_are_ignored(self, feed):
        tool = json.dumps({"event": "step_update", "step_update": {"step_type": "tool", "text_delta": "ls"}})
        user = json.dumps({"event": "step_update", "step_update": {"step_type": "user_input", "text_delta": "q"}})
        empty = step("", "ACTIVE")
        feed(INIT, tool, user, empty, "[1, 2]", json.dumps({"event": "mystery"}), step("ok", "DONE"), result("ok"))
        assert AntigravityChat().chat("q") == "ok"

    def test_lines_split_across_chunks_are_reassembled(self, feed):
        text = "\n".join([INIT, step("Hello", "DONE"), result("Hello")]) + "\n"
        feed(as_chunks=[text[:17], text[17:60], text[60:]])
        assert AntigravityChat().chat("q") == "Hello"

    def test_last_line_without_trailing_newline(self, feed):
        feed(as_chunks=[INIT + "\n" + step("x", "DONE") + "\n" + result("x")])
        assert AntigravityChat().chat("q") == "x"

    def test_failed_run_raises_with_the_cli_error(self, feed):
        feed(INIT, result(None, status="ERROR", error="invalid model selection"))
        chat = AntigravityChat()
        with pytest.raises(LLMError, match=r"status=ERROR.*invalid model selection"):
            chat.chat("q")
        assert chat.conversation_history == []

    def test_failed_run_without_a_message(self, feed):
        feed(result(None, status="CANCELED"))
        with pytest.raises(LLMError, match="no error message"):
            AntigravityChat().chat("q")

    def test_no_result_event_keeps_the_streamed_text(self, feed):
        feed(INIT, step("par", "ACTIVE"), step("tial", "ACTIVE"))
        assert AntigravityChat().chat("q") == "partial"

    def test_no_result_event_flushes_a_held_fragment_only_if_nothing_streamed(self, feed):
        feed(INIT, step("A", "ACTIVE"), step("B", "DONE"))
        assert AntigravityChat().chat("q") == "A"  # held DONE ignored: it may repeat the text

    def test_mismatching_result_keeps_the_streamed_text_and_warns(self, feed, caplog):
        feed(INIT, step("streamed", "ACTIVE"), result("something else"))
        with caplog.at_level(logging.WARNING, logger="pyllmrouter.providers.antigravity_cli"):
            assert AntigravityChat().chat("q") == "streamed"
        assert "differs" in caplog.text

    def test_plain_text_output_is_passed_through(self, feed):
        feed(as_chunks=["Just text\n", "more text\n"])
        assert AntigravityChat().chat("q") == "Just text\nmore text\n"

    def test_non_json_noise_after_json_is_ignored(self, feed):
        feed(INIT, "WARNING: something", step("ok", "DONE"), result("ok"))
        assert AntigravityChat().chat("q") == "ok"


class TestInvocation:
    def test_prompt_system_model_and_isolation(self, feed):
        holder = feed(INIT, step("ok", "DONE"), result("ok"))
        chat = AntigravityChat("gemini-x", timeout=9)
        chat.set_system_message("be brief")
        chat.chat("hi", temperature=0.2, max_tokens=5)
        argv, kwargs = holder["argv"], holder["kwargs"]
        assert argv[1] == "-p"
        assert argv[2] == "<system>\nbe brief\n</system>\nhi"
        assert argv[-2:] == ["--model", "gemini-x"]
        assert kwargs["timeout"] == pytest.approx(9.0)
        assert kwargs["label"] == "agy"
        assert Path(kwargs["cwd"]).name.startswith("pyllmrouter-agy-")  # empty throwaway working directory

    def test_multi_turn_prompt_is_a_transcript(self, feed):
        holder = feed(INIT, step("a", "DONE"), result("a"))
        chat = AntigravityChat()
        chat.chat("one")
        chat.chat("two")
        prompt = holder["argv"][2]
        assert "<assistant>\na\n</assistant>" in prompt
        assert "<user>\ntwo\n</user>" in prompt

    def test_prompt_too_long_for_a_command_line(self, feed, monkeypatch):
        feed(result("x"))
        monkeypatch.setattr(antigravity_cli, "_MAX_PROMPT_CHARS", 10)
        chat = AntigravityChat()
        with pytest.raises(InvalidRequestError, match="limit 10"):
            chat.chat("this prompt is longer than ten characters")
        assert chat.conversation_history == []

    def test_unauthenticated_run_gets_an_actionable_message(self, monkeypatch, agy):
        def fake(*_a, **_k):
            raise CliError("agy exited with status 1", returncode=1, stderr="Error: Authentication required")
            yield  # pragma: no cover  (makes this a generator)

        monkeypatch.setattr(antigravity_cli, "stream_process", fake)
        with pytest.raises(LLMError, match="not signed in"):
            AntigravityChat().chat("q")

    def test_real_unauthenticated_stderr_is_mapped_without_leaking_the_oauth_url(self, monkeypatch, agy):
        # Shape of what agy 1.5.20 printed on stderr when run headless without a sign-in (URL shortened).
        stderr = (
            "Your browser should open automatically. If not:\n\n"
            "https://accounts.google.com/o/oauth2/auth?access_type=offline&client_id=X&state=SECRET-STATE\n\n"
            "If you aren't automatically redirected, paste the authorization code below:\n"
        )

        def fake(*_a, **_k):
            raise CliError("agy exited with status 1: " + stderr, returncode=1, stderr=stderr)
            yield  # pragma: no cover

        monkeypatch.setattr(antigravity_cli, "stream_process", fake)
        with pytest.raises(LLMError, match="not signed in") as info:
            AntigravityChat().chat("q")
        assert "SECRET-STATE" not in str(info.value)
        assert "accounts.google.com" not in str(info.value)

    def test_other_cli_failures_propagate(self, monkeypatch, agy):
        def fake(*_a, **_k):
            raise CliError("agy exited with status 9: kaput", returncode=9, stderr="kaput")
            yield  # pragma: no cover

        monkeypatch.setattr(antigravity_cli, "stream_process", fake)
        with pytest.raises(LLMError, match="status 9"):
            AntigravityChat().chat("q")


class TestRealSubprocess:
    """Drive the whole stack (runner + parser + history) with a real child process."""

    def test_end_to_end_with_a_scripted_child(self, agy, monkeypatch):
        events = [INIT, step("Hel", "ACTIVE"), step("lo", "DONE"), result("Hello")]
        code = "import sys; sys.stdout.buffer.write(" + repr(("\n".join(events) + "\n").encode()) + ")"
        chat = AntigravityChat()
        monkeypatch.setattr(chat, "_command", lambda _prompt: [sys.executable, "-c", code])
        assert list(chat.chat_stream("hi")) == ["Hel", "lo"]
        assert chat.get_history()[-1] == {"role": "assistant", "content": "Hello"}

    def test_nonzero_exit_with_authentication_message(self, agy, monkeypatch):
        code = "import sys; sys.stderr.write('authentication required'); sys.exit(1)"
        chat = AntigravityChat()
        monkeypatch.setattr(chat, "_command", lambda _prompt: [sys.executable, "-c", code])
        with pytest.raises(LLMError, match="not signed in"):
            chat.chat("hi")
