"""OpenAI Codex through the official Python SDK or the Codex CLI.

Codex usage is included in ChatGPT Plus, Pro and Business plans: run ``codex`` once and choose
**Sign in with ChatGPT** to authenticate via OAuth on your subscription (instead of an API key).

Two interchangeable transports, chosen by ``backend``:

* ``"sdk"`` - the official ``openai-codex`` package (``import openai_codex``). It starts a pinned
  ``codex app-server`` runtime itself and streams ``item/agentMessage/delta`` notifications.
* ``"cli"`` - ``codex exec -`` as a subprocess (prompt on stdin, final message on stdout).
* ``"auto"`` (default) - the SDK when it is installed, otherwise the CLI.

Both run as *plain chat*: read-only sandbox, approvals denied (SDK) / never asked (``exec``), an
empty temporary working directory and no stored session. ``temperature`` and ``max_tokens`` are
not supported and are ignored.

Environment:
    CODEX_CLI_PATH: ``codex`` executable (default: ``codex`` on ``PATH``).
    CODEX_MODEL: Default model; unset = the account/config default.
    CODEX_HOME: Codex state directory (default ``~/.codex``; holds ``auth.json``).
    CODEX_TIMEOUT: Seconds before a turn is aborted (default 600).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pyllmrouter._process import CliError, stream_process
from pyllmrouter._util import find_executable, getenv_first, module_available
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus, render_prompt, split_system
from pyllmrouter.errors import InvalidRequestError, LLMError, ProviderUnavailableError, TransientLLMError

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 600.0
_STATUS_TIMEOUT_S = 15
_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*")
_BACKENDS = frozenset({"auto", "sdk", "cli"})
_DELTA_METHOD = "item/agentMessage/delta"
_AUTH_HINT = re.compile(r"log(in|ged in)|auth|401|unauthori[sz]ed|api[_ ]key|sign in", re.IGNORECASE)


def codex_executable() -> str | None:
    """Locate the ``codex`` CLI (``CODEX_CLI_PATH`` or ``PATH``).

    Returns:
        Path to the executable, or ``None``.
    """
    return find_executable(os.environ.get("CODEX_CLI_PATH"), "codex")


def codex_auth_file() -> Path:
    """Return the path of the cached Codex credentials.

    Returns:
        ``$CODEX_HOME/auth.json`` (default ``~/.codex/auth.json``).
    """
    home = getenv_first("CODEX_HOME")
    return (Path(home) if home else Path.home() / ".codex") / "auth.json"


def codex_login_status() -> tuple[bool, str]:
    """Report whether Codex has stored credentials (ChatGPT sign-in or API key).

    Uses ``codex login status`` (exit status 0 = credentials present) and falls back to the
    credentials file when the CLI cannot be run. The CLI's own output is never echoed because it
    can contain a masked key.

    Returns:
        ``(signed_in, detail)``.
    """
    cli = codex_executable()
    if cli:
        try:
            proc = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - fixed argv, no shell
                [cli, "login", "status"],
                capture_output=True,
                text=True,
                timeout=_STATUS_TIMEOUT_S,
                check=False,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            logger.debug("codex login status failed", exc_info=True)
        else:
            output = f"{proc.stdout}\n{proc.stderr}".lower()
            if proc.returncode == 0:
                method = (
                    "ChatGPT sign-in" if "chatgpt" in output else "API key" if "api key" in output else "stored login"
                )
                return True, f"signed in ({method})"
            return False, "not signed in (run `codex`, then choose Sign in with ChatGPT)"
    if codex_auth_file().is_file():
        return True, f"credentials found at {codex_auth_file()}"
    return False, "not signed in (run `codex`, then choose Sign in with ChatGPT)"


class CodexChat(BaseChat):
    """Codex backend (priority 6): official Python SDK or CLI.

    Attributes:
        backend: ``"auto"``, ``"sdk"`` or ``"cli"``.
        timeout: Seconds before a turn is aborted.
    """

    provider: ClassVar[Provider] = Provider.CODEX
    extra: ClassVar[str] = "codex"
    default_model: ClassVar[str] = ""  # empty -> the account / config default model
    model_env: ClassVar[tuple[str, ...]] = ("CODEX_MODEL",)

    def __init__(self, model: str | None = None, *, backend: str = "auto", timeout: float | None = None) -> None:
        """Create the chat.

        Args:
            model: Model id; blank uses ``CODEX_MODEL`` then the Codex default.
            backend: ``"auto"`` (SDK if installed, else CLI), ``"sdk"`` or ``"cli"``.
            timeout: Seconds before a turn is aborted; ``None`` uses ``CODEX_TIMEOUT`` or 600.

        Raises:
            InvalidRequestError: For an invalid backend or model id.
        """
        super().__init__(model)
        if backend not in _BACKENDS:
            raise InvalidRequestError(f"Invalid Codex backend {backend!r}; expected one of {sorted(_BACKENDS)}")
        if self.model and not _MODEL_RE.fullmatch(self.model):
            raise InvalidRequestError(f"Invalid Codex model id: {self.model!r}")
        self.backend = backend
        self.timeout = timeout or float(getenv_first("CODEX_TIMEOUT") or _DEFAULT_TIMEOUT_S)

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: SDK or CLI present, and credentials stored (``codex login status``).

        Returns:
            The probe result.
        """
        sdk, cli = module_available("openai_codex"), codex_executable()
        if not (sdk or cli):
            return ProviderStatus(
                cls.provider,
                False,
                "neither openai-codex nor the codex CLI is installed (npm install -g @openai/codex)",
            )
        signed_in, detail = codex_login_status()
        transport = "SDK" if sdk else "CLI"
        return ProviderStatus(cls.provider, signed_in, f"{detail} [{transport}]")

    def _resolve_backend(self) -> str:
        """Pick the concrete transport for this call.

        Returns:
            ``"sdk"`` or ``"cli"``.

        Raises:
            ProviderUnavailableError: If the requested transport is not installed.
        """
        if self.backend in {"auto", "sdk"} and module_available("openai_codex"):
            return "sdk"
        if self.backend == "sdk":
            raise ProviderUnavailableError(
                "Python package 'openai_codex' is not installed: pip install 'pyllmrouter[codex]'"
            )
        if codex_executable():
            return "cli"
        raise ProviderUnavailableError(
            "Codex is not installed: pip install 'pyllmrouter[codex]' or npm install -g @openai/codex"
        )

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Stream one Codex turn.

        Args:
            messages: Full message list; flattened into one prompt (system -> developer instructions).
            temperature: Ignored (not supported by Codex).
            max_tokens: Ignored (not supported by Codex).

        Returns:
            Iterator over text chunks.
        """
        if temperature is not None or max_tokens is not None:
            logger.debug("codex ignores temperature/max_tokens")
        system, turns = split_system(messages)
        prompt = render_prompt(turns)
        if self._resolve_backend() == "sdk":
            return self._stream_sdk(prompt, system)
        return self._stream_cli(prompt, system)

    # ------------------------------------------------------------------ SDK transport
    def _stream_sdk(self, prompt: str, system: str) -> Iterator[str]:
        """Run one ephemeral, read-only thread through ``openai_codex``.

        Args:
            prompt: Rendered user prompt.
            system: System prompt ("" for none), passed as developer instructions.

        Yields:
            Text chunks from ``item/agentMessage/delta`` notifications.

        Raises:
            TransientLLMError: If the Codex server reports it is busy.
            LLMError: On a failed or timed-out turn, or any SDK error.
        """
        from openai_codex import ApprovalMode, Codex, CodexError, Sandbox, ServerBusyError

        timed_out = threading.Event()
        with tempfile.TemporaryDirectory(prefix="pyllmrouter-codex-") as workdir:
            try:
                with Codex() as codex:
                    thread = codex.thread_start(
                        model=self.model or None,
                        sandbox=Sandbox.read_only,
                        approval_mode=ApprovalMode.deny_all,
                        ephemeral=True,
                        cwd=workdir,
                        developer_instructions=system or None,
                    )
                    handle = thread.turn(prompt)

                    def _abort() -> None:
                        timed_out.set()
                        try:
                            handle.interrupt()
                        except Exception:
                            logger.debug("codex interrupt failed", exc_info=True)

                    timer = threading.Timer(self.timeout, _abort)
                    timer.daemon = True
                    timer.start()
                    try:
                        yield from _read_sdk_stream(handle.stream())
                    finally:
                        timer.cancel()
            except ServerBusyError as exc:
                raise TransientLLMError(f"Codex server busy: {exc}") from exc
            except CodexError as exc:
                raise LLMError(f"Codex SDK error: {exc}") from exc
        if timed_out.is_set():
            raise LLMError(f"Codex timed out after {self.timeout:.0f}s")

    # ------------------------------------------------------------------ CLI transport
    def _cli_command(self) -> list[str]:
        """Build the ``codex exec`` argv (the prompt is sent on stdin).

        Returns:
            Argument vector.
        """
        cmd = [codex_executable() or "codex", "exec", "--skip-git-repo-check", "--color", "never", "-s", "read-only"]
        if self.model:
            cmd += ["-m", self.model]
        return [*cmd, "-"]

    def _stream_cli(self, prompt: str, system: str) -> Iterator[str]:
        """Run ``codex exec -`` and stream its stdout (the final agent message).

        Args:
            prompt: Rendered user prompt.
            system: System prompt ("" for none), prepended in a ``<system>`` block.

        Yields:
            Text chunks.

        Raises:
            LLMError: On timeout, a non-zero exit status or a login problem.
        """
        if system:
            prompt = f"<system>\n{system}\n</system>\n{prompt}"
        with tempfile.TemporaryDirectory(prefix="pyllmrouter-codex-") as workdir:
            try:
                yield from stream_process(
                    self._cli_command(), label="Codex CLI", timeout=self.timeout, stdin_data=prompt, cwd=workdir
                )
            except CliError as exc:
                if _AUTH_HINT.search(exc.stderr):
                    raise LLMError(
                        "Codex CLI is not authenticated: run `codex` and choose Sign in with ChatGPT"
                    ) from exc
                raise


def _read_sdk_stream(notifications: Iterator[Any]) -> Iterator[str]:
    """Convert Codex SDK notifications into text chunks.

    Args:
        notifications: ``TurnHandle.stream()`` output.

    Yields:
        Delta text; if the model sent no deltas, the text of the completed agent message.

    Raises:
        LLMError: If the turn finished as ``failed``.
    """
    saw_delta = False
    final_text: str | None = None
    for note in notifications:
        method = getattr(note, "method", "")
        payload = getattr(note, "payload", None)
        if method == _DELTA_METHOD:
            delta = getattr(payload, "delta", "")
            if delta:
                saw_delta = True
                yield delta
        elif method == "item/completed":
            item = getattr(payload, "item", None)
            item = getattr(item, "root", item)
            kind = getattr(item, "type", None)
            if str(getattr(kind, "value", kind)) in {"agentMessage", "agent_message"}:
                final_text = getattr(item, "text", None) or final_text
        elif method == "turn/completed":
            turn = getattr(payload, "turn", None)
            status = getattr(turn, "status", None)
            if str(getattr(status, "value", status)) == "failed":
                error = getattr(turn, "error", None)
                raise LLMError(f"Codex turn failed: {getattr(error, 'message', None) or error or 'no error message'}")
    if not saw_delta and final_text:
        yield final_text
