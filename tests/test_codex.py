"""Tests for the Codex backend: SDK transport (fake openai_codex), CLI transport, login probing."""

from __future__ import annotations

import subprocess
import sys
import threading
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from pyllmrouter._process import CliError
from pyllmrouter.errors import InvalidRequestError, LLMError, ProviderUnavailableError, TransientLLMError
from pyllmrouter.providers import codex
from pyllmrouter.providers.codex import CodexChat


class FakeCodexError(Exception):
    pass


class FakeServerBusyError(FakeCodexError):
    pass


def note(method: str, **payload: Any) -> SimpleNamespace:
    return SimpleNamespace(method=method, payload=SimpleNamespace(**payload))


def delta(text: str) -> SimpleNamespace:
    return note("item/agentMessage/delta", delta=text, turn_id="t")


def completed(status: str = "completed", error: Any = None) -> SimpleNamespace:
    return note("turn/completed", turn=SimpleNamespace(status=SimpleNamespace(value=status), error=error))


def agent_item(text: str) -> SimpleNamespace:
    item = SimpleNamespace(type=SimpleNamespace(value="agentMessage"), text=text)
    return note("item/completed", item=SimpleNamespace(root=item))


@pytest.fixture
def fake_sdk(monkeypatch):
    """Install a fake ``openai_codex`` module; ``state.notes`` drives what the turn streams."""
    state = SimpleNamespace(
        notes=[], thread_kwargs=None, prompt=None, interrupted=threading.Event(), block=None, startup=[]
    )

    class Handle:
        def stream(self):
            if state.block:
                state.block.wait(5)
            yield from state.notes

        def interrupt(self):
            state.interrupted.set()
            if state.block:
                state.block.set()

    class Thread:
        def turn(self, prompt):
            state.prompt = prompt
            return Handle()

    class Codex:
        def __init__(self):
            # ``startup`` is consumed one entry per Codex() construction: an exception is raised, None proceeds.
            failure = state.startup.pop(0) if state.startup else None
            if failure:
                raise failure

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def thread_start(self, **kwargs):
            state.thread_kwargs = kwargs
            state.workdir_existed = Path(kwargs["cwd"]).is_dir()
            return Thread()

    module: Any = ModuleType("openai_codex")
    module.__spec__ = ModuleSpec("openai_codex", None)  # find_spec() raises for a spec-less stub
    module.Codex = Codex
    module.CodexError = FakeCodexError
    module.ServerBusyError = FakeServerBusyError
    module.ApprovalMode = SimpleNamespace(deny_all="DENY_ALL", auto_review="AUTO")
    module.Sandbox = SimpleNamespace(read_only="READ_ONLY")
    monkeypatch.setitem(sys.modules, "openai_codex", module)
    return state


class TestLoginStatus:
    def _run(self, monkeypatch, *, code=0, out="", err="", error=None):
        monkeypatch.setattr(codex, "codex_executable", lambda: "/bin/codex")

        def fake_run(argv, **kwargs):
            assert argv == ["/bin/codex", "login", "status"]
            if error:
                raise error
            return SimpleNamespace(returncode=code, stdout=out, stderr=err)

        monkeypatch.setattr(subprocess, "run", fake_run)

    def test_chatgpt_sign_in(self, monkeypatch):
        self._run(monkeypatch, out="Logged in using ChatGPT")
        assert codex.codex_login_status() == (True, "signed in (ChatGPT sign-in)")

    def test_api_key_is_reported_without_echoing_the_cli_output(self, monkeypatch):
        self._run(monkeypatch, out="API key configured - sk-abc***xyz")
        ok, detail = codex.codex_login_status()
        assert ok is True
        assert detail == "signed in (API key)"
        assert "sk-" not in detail

    def test_unknown_method_with_status_zero(self, monkeypatch):
        self._run(monkeypatch, out="ok")
        assert codex.codex_login_status() == (True, "signed in (stored login)")

    def test_not_signed_in(self, monkeypatch):
        self._run(monkeypatch, code=1, err="Not logged in")
        ok, detail = codex.codex_login_status()
        assert ok is False
        assert "Sign in with ChatGPT" in detail

    def test_cli_failure_falls_back_to_the_credentials_file(self, monkeypatch, tmp_path):
        self._run(monkeypatch, error=OSError("cannot run"))
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
        assert codex.codex_login_status()[0] is False
        (tmp_path / "codex-home").mkdir()
        (tmp_path / "codex-home" / "auth.json").write_text("{}")
        assert codex.codex_login_status()[0] is True

    def test_no_cli_uses_default_home(self, monkeypatch, tmp_path):
        monkeypatch.setattr(codex, "codex_executable", lambda: None)
        assert codex.codex_login_status()[0] is False
        (tmp_path / "home" / ".codex").mkdir()
        (tmp_path / "home" / ".codex" / "auth.json").write_text("{}")
        assert codex.codex_login_status()[0] is True


class TestAvailability:
    def test_neither_sdk_nor_cli(self, monkeypatch):
        monkeypatch.setattr(codex, "module_available", lambda _m: False)
        monkeypatch.setattr(codex, "codex_executable", lambda: None)
        status = CodexChat.check_available()
        assert status.available is False
        assert "npm install -g @openai/codex" in status.detail

    @pytest.mark.parametrize(("sdk", "label"), [(True, "SDK"), (False, "CLI")])
    def test_signed_in_reports_the_transport(self, monkeypatch, sdk, label):
        monkeypatch.setattr(codex, "module_available", lambda _m: sdk)
        monkeypatch.setattr(codex, "codex_executable", lambda: "/bin/codex")
        monkeypatch.setattr(codex, "codex_login_status", lambda: (True, "signed in (ChatGPT sign-in)"))
        status = CodexChat.check_available()
        assert status.available is True
        assert status.detail.endswith(f"[{label}]")

    def test_installed_but_not_signed_in(self, monkeypatch):
        monkeypatch.setattr(codex, "module_available", lambda _m: True)
        monkeypatch.setattr(codex, "codex_executable", lambda: None)
        monkeypatch.setattr(codex, "codex_login_status", lambda: (False, "not signed in"))
        assert CodexChat.check_available().available is False


class TestConstruction:
    def test_defaults_and_environment(self, monkeypatch):
        chat = CodexChat()
        assert (chat.model, chat.backend) == ("", "auto")
        assert chat.timeout == pytest.approx(600.0)
        monkeypatch.setenv("CODEX_MODEL", "gpt-x")
        monkeypatch.setenv("CODEX_TIMEOUT", "30")
        chat = CodexChat()
        assert chat.model == "gpt-x"
        assert chat.timeout == pytest.approx(30.0)
        assert CodexChat(timeout=5).timeout == pytest.approx(5.0)

    def test_validation(self):
        with pytest.raises(InvalidRequestError, match="backend"):
            CodexChat(backend="http")
        with pytest.raises(InvalidRequestError, match="model id"):
            CodexChat("bad model & calc")

    def test_backend_resolution(self, monkeypatch):
        monkeypatch.setattr(codex, "codex_executable", lambda: "/bin/codex")
        monkeypatch.setattr(codex, "module_available", lambda _m: True)
        assert CodexChat()._resolve_backend() == "sdk"
        assert CodexChat(backend="cli")._resolve_backend() == "cli"
        monkeypatch.setattr(codex, "module_available", lambda _m: False)
        assert CodexChat()._resolve_backend() == "cli"
        with pytest.raises(ProviderUnavailableError, match=r"pyllmrouter\[codex\]"):
            CodexChat(backend="sdk")._resolve_backend()
        monkeypatch.setattr(codex, "codex_executable", lambda: None)
        with pytest.raises(ProviderUnavailableError, match="not installed"):
            CodexChat()._resolve_backend()


class TestSdkTransport:
    def test_streams_deltas_as_plain_read_only_chat(self, fake_sdk):
        fake_sdk.notes = [delta("po"), delta("ng"), completed()]
        chat = CodexChat("gpt-x", backend="sdk")
        chat.set_system_message("be brief")
        assert list(chat.chat_stream("ping", temperature=0.2, max_tokens=5)) == ["po", "ng"]
        kwargs = fake_sdk.thread_kwargs
        assert kwargs["model"] == "gpt-x"
        assert kwargs["sandbox"] == "READ_ONLY"
        assert kwargs["approval_mode"] == "DENY_ALL"  # nothing can ask for approval in plain chat
        assert kwargs["ephemeral"] is True
        assert kwargs["developer_instructions"] == "be brief"
        assert fake_sdk.workdir_existed  # an empty throwaway working directory...
        assert not Path(kwargs["cwd"]).exists()  # ...removed afterwards
        assert fake_sdk.prompt == "ping"
        assert chat.get_history()[-1] == {"role": "assistant", "content": "pong"}

    def test_blank_model_and_no_system_become_none(self, fake_sdk):
        fake_sdk.notes = [delta("x"), completed()]
        CodexChat(backend="sdk").chat("q")
        assert fake_sdk.thread_kwargs["model"] is None
        assert fake_sdk.thread_kwargs["developer_instructions"] is None

    def test_completed_message_is_used_when_no_deltas_arrive(self, fake_sdk):
        fake_sdk.notes = [agent_item("whole message"), completed()]
        assert CodexChat(backend="sdk").chat("q") == "whole message"

    def test_deltas_win_over_the_completed_message(self, fake_sdk):
        fake_sdk.notes = [delta("A"), delta("B"), agent_item("AB"), completed()]
        assert CodexChat(backend="sdk").chat("q") == "AB"

    def test_unrelated_notifications_and_items_are_ignored(self, fake_sdk):
        other = note("item/completed", item=SimpleNamespace(type="commandExecution", text="ls"))
        fake_sdk.notes = [note("thread/started"), other, delta("ok"), completed()]
        assert CodexChat(backend="sdk").chat("q") == "ok"

    def test_failed_turn_raises_and_rolls_back(self, fake_sdk):
        fake_sdk.notes = [completed("failed", SimpleNamespace(message="rate limited by account"))]
        chat = CodexChat(backend="sdk")
        with pytest.raises(LLMError, match="rate limited by account"):
            chat.chat("q")
        assert chat.conversation_history == []

    def test_failed_turn_without_message(self, fake_sdk):
        fake_sdk.notes = [completed("failed", None)]
        with pytest.raises(LLMError, match="no error message"):
            CodexChat(backend="sdk").chat("q")

    def test_server_busy_is_transient_and_retried(self, fake_sdk):
        fake_sdk.startup = [FakeServerBusyError("busy")] * 3  # first attempt + 2 retries
        chat = CodexChat(backend="sdk")
        with pytest.raises(TransientLLMError, match="busy"):
            chat.chat("q")  # all attempts busy -> surfaced as transient once the retries are used up
        assert fake_sdk.startup == []

    def test_server_busy_then_success(self, fake_sdk):
        fake_sdk.startup = [FakeServerBusyError("busy")]
        fake_sdk.notes = [delta("ok"), completed()]
        assert CodexChat(backend="sdk").chat("q") == "ok"  # one transient failure is retried transparently

    def test_other_sdk_errors_become_llm_errors_and_are_not_retried(self, fake_sdk):
        fake_sdk.startup = [FakeCodexError("transport closed"), None]
        with pytest.raises(LLMError, match="Codex SDK error: transport closed") as info:
            CodexChat(backend="sdk").chat("q")
        assert not isinstance(info.value, TransientLLMError)
        assert len(fake_sdk.startup) == 1  # exactly one attempt was consumed

    def test_timeout_interrupts_the_turn(self, fake_sdk):
        fake_sdk.block = threading.Event()  # the turn "hangs" until interrupted
        fake_sdk.notes = []
        chat = CodexChat(backend="sdk", timeout=0.3)
        with pytest.raises(LLMError, match="timed out"):
            chat.chat("q")
        assert fake_sdk.interrupted.is_set()


class TestCliTransport:
    def test_command_shape(self, monkeypatch):
        monkeypatch.setattr(codex, "codex_executable", lambda: "/bin/codex")
        assert CodexChat(backend="cli")._cli_command() == [
            "/bin/codex", "exec", "--skip-git-repo-check", "--color", "never", "-s", "read-only", "-",
        ]  # fmt: skip
        assert CodexChat("gpt-x", backend="cli")._cli_command()[-3:] == ["-m", "gpt-x", "-"]

    def test_prompt_travels_on_stdin_in_an_empty_directory(self, monkeypatch):
        monkeypatch.setattr(codex, "codex_executable", lambda: "/bin/codex")
        seen = {}

        def fake_stream_process(argv, **kwargs):
            seen.update(argv=list(argv), **kwargs)
            return iter(["answer"])

        monkeypatch.setattr(codex, "stream_process", fake_stream_process)
        chat = CodexChat(backend="cli", timeout=11)
        chat.set_system_message("be brief")
        assert chat.chat("hi") == "answer"
        assert seen["stdin_data"] == "<system>\nbe brief\n</system>\nhi"
        assert seen["label"] == "Codex CLI"
        assert seen["timeout"] == pytest.approx(11.0)
        assert Path(seen["cwd"]).name.startswith("pyllmrouter-codex-")

    def test_login_problems_get_an_actionable_message(self, monkeypatch):
        monkeypatch.setattr(codex, "codex_executable", lambda: "/bin/codex")

        def fake(*_a, **_k):
            raise CliError("Codex CLI exited with status 1", returncode=1, stderr="Error: not logged in")
            yield  # pragma: no cover

        monkeypatch.setattr(codex, "stream_process", fake)
        with pytest.raises(LLMError, match="Sign in with ChatGPT"):
            CodexChat(backend="cli").chat("q")

    def test_other_cli_failures_propagate_unchanged(self, monkeypatch):
        monkeypatch.setattr(codex, "codex_executable", lambda: "/bin/codex")

        def fake(*_a, **_k):
            raise CliError("Codex CLI exited with status 2: sandbox exploded", returncode=2, stderr="sandbox exploded")
            yield  # pragma: no cover

        monkeypatch.setattr(codex, "stream_process", fake)
        with pytest.raises(LLMError, match="sandbox exploded"):
            CodexChat(backend="cli").chat("q")

    def test_real_subprocess_end_to_end(self, monkeypatch):
        monkeypatch.setattr(codex, "codex_executable", lambda: sys.executable)
        chat = CodexChat(backend="cli")
        code = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read().upper())"
        monkeypatch.setattr(chat, "_cli_command", lambda: [sys.executable, "-c", code])
        assert chat.chat("ping") == "PING"
