"""Gemini models through the Antigravity CLI (``agy``), signed in with a Google account.

Google retired "Sign in with Google" for individual accounts in the legacy Gemini CLI on
2026-06-18 and migrated those users (Free, Google AI Pro, Google AI Ultra) to the Antigravity
CLI, a standalone binary that uses the plan's quota. pyllmrouter therefore drives ``agy`` in
headless mode through :mod:`subprocess`::

    agy -p "<prompt>" --output-format stream-json [--model <slug>] [--mode <mode>]

The answer is streamed from ``agent_response`` ``text_delta`` events and reconciled against the
final ``result.response``. The CLI runs in an empty temporary directory so the agent has no
project files to touch. ``temperature`` and ``max_tokens`` are not exposed by the CLI and are
ignored.

Environment:
    AGY_CLI_PATH: Executable name or path (default ``agy``; the default install locations
        ``%LOCALAPPDATA%\\agy\\bin`` / ``~/.local/bin`` are searched too).
    AGY_CLI_TIMEOUT: Seconds before the process is killed (default 600).
    AGY_CLI_MODEL: Default model slug (see ``agy models``).
    AGY_CLI_MODE: Optional ``--mode`` (``accept-edits``, ``auto`` or ``plan``); unset = CLI default.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pyllmrouter._process import CliError, stream_process
from pyllmrouter._util import find_executable, getenv_first
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus, render_prompt, split_system
from pyllmrouter.errors import InvalidRequestError, LLMError, ProviderUnavailableError

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 600.0
_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*")
_MODES = frozenset({"accept-edits", "auto", "plan"})
_MAX_PROMPT_CHARS = 30_000 if os.name == "nt" else 120_000  # the prompt travels as one argv element
_SUCCESS = "SUCCESS"
# What an unauthenticated `agy -p` prints on stderr (seen on agy 1.5.20): a browser sign-in prompt with an OAuth URL.
_AUTH_HINT = re.compile(
    r"authentication required|accounts\.google\.com|authorization code|browser should open|not logged into",
    re.IGNORECASE,
)
_LOG_TAIL_BYTES = 65_536
_LOG_TAIL_LINES = 200
_NOT_LOGGED_IN_MARKER = "not logged into antigravity"


def _default_install_dirs() -> list[Path]:
    """List the standard install locations of ``agy`` (used when ``PATH`` was not updated).

    Returns:
        Candidate directories.
    """
    dirs = [Path.home() / ".local" / "bin"]
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        dirs.insert(0, Path(local_app_data) / "agy" / "bin")
    return dirs


def agy_executable() -> str | None:
    """Locate the Antigravity CLI executable.

    Returns:
        Path to ``agy``, or ``None``.
    """
    found = find_executable(os.environ.get("AGY_CLI_PATH"), "agy")
    if found:
        return found
    for directory in _default_install_dirs():
        for name in ("agy.exe", "agy"):
            candidate = directory / name
            if candidate.is_file():
                return str(candidate)
    return None


def agy_state_dir() -> Path:
    """Return the CLI's settings/state directory (created the first time ``agy`` runs).

    Returns:
        ``~/.gemini/antigravity-cli``.
    """
    return Path.home() / ".gemini" / "antigravity-cli"


def agy_log_reports_not_logged_in() -> bool:
    """Tell whether the CLI's own log recently complained that nobody is signed in.

    The sign-in itself lives in the OS keyring and cannot be inspected for free, but ``agy`` logs
    ``You are not logged into Antigravity`` whenever it runs unauthenticated. Only the last 200
    lines of ``cli.log`` are examined, so the complaint ages out once the CLI has been used
    successfully. Read-only, best effort: any problem means "no evidence".

    Returns:
        True if the recent log contains the not-logged-in complaint.
    """
    try:
        with (agy_state_dir() / "cli.log").open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - _LOG_TAIL_BYTES))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return False
    return any(_NOT_LOGGED_IN_MARKER in line.lower() for line in tail.splitlines()[-_LOG_TAIL_LINES:])


class AntigravityChat(BaseChat):
    """Antigravity CLI (``agy``) backend (priority 5).

    Attributes:
        executable: Resolved ``agy`` path.
        timeout: Seconds before the process is killed.
        mode: Optional ``--mode`` value.
    """

    provider: ClassVar[Provider] = Provider.ANTIGRAVITY
    default_model: ClassVar[str] = ""  # empty -> the CLI's own default model
    model_env: ClassVar[tuple[str, ...]] = ("AGY_CLI_MODEL",)

    def __init__(self, model: str | None = None, *, timeout: float | None = None, mode: str | None = None) -> None:
        """Create the chat, failing fast when the CLI is not installed.

        Args:
            model: Model slug for ``--model`` (see ``agy models``); blank uses the CLI default.
            timeout: Seconds before the CLI is killed; ``None`` uses ``AGY_CLI_TIMEOUT`` or 600.
            mode: Optional ``--mode``; ``None`` uses ``AGY_CLI_MODE`` or the CLI default.

        Raises:
            ProviderUnavailableError: If ``agy`` is missing or is a ``.cmd``/``.bat`` wrapper.
            InvalidRequestError: For an invalid model slug or mode.
        """
        super().__init__(model)
        if self.model and not _MODEL_RE.fullmatch(self.model):
            raise InvalidRequestError(f"Invalid Antigravity model slug: {self.model!r}")
        self.mode = mode or getenv_first("AGY_CLI_MODE")
        if self.mode and self.mode not in _MODES:
            raise InvalidRequestError(f"Invalid agy mode {self.mode!r}; expected one of {sorted(_MODES)}")
        self.executable = agy_executable()
        if not self.executable:
            raise ProviderUnavailableError(
                "Antigravity CLI (agy) not found. Install it: "
                "Windows `irm https://antigravity.google/cli/install.ps1 | iex`, "
                "Linux/macOS/WSL `curl -fsSL https://antigravity.google/cli/install.sh | bash` (or set AGY_CLI_PATH)"
            )
        if self.executable.lower().endswith((".cmd", ".bat")):
            raise ProviderUnavailableError("agy must be the native binary, not a .cmd/.bat wrapper")
        self.timeout = timeout or float(getenv_first("AGY_CLI_TIMEOUT") or _DEFAULT_TIMEOUT_S)

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: ``agy`` installed, run at least once, and not reporting "not logged in".

        The sign-in itself lives in the OS keyring and cannot be inspected for free, so the
        probe uses two pieces of evidence: the CLI's state directory (created on first run) and
        the absence of a recent "not logged into Antigravity" complaint in its log. Sign-in is
        only truly verified by the first request.

        Returns:
            The probe result.
        """
        exe = agy_executable()
        if not exe:
            return ProviderStatus(cls.provider, False, "agy not found (install: https://antigravity.google/cli)")
        if not agy_state_dir().is_dir():
            return ProviderStatus(cls.provider, False, f"agy found ({exe}) but never run: run `agy` once to sign in")
        if agy_log_reports_not_logged_in():
            return ProviderStatus(
                cls.provider, False, f"agy found ({exe}) but not signed in: run `agy` and finish the browser sign-in"
            )
        return ProviderStatus(cls.provider, True, f"agy found ({exe}); sign-in is verified on first use")

    def _command(self, prompt: str) -> list[str]:
        """Build the argv of one headless invocation.

        Args:
            prompt: The complete prompt text.

        Returns:
            Argument vector.
        """
        # --disable-slash-commands: a user prompt starting with "/" must never run a CLI command.
        cmd = [self.executable or "agy", "-p", prompt, "--output-format", "stream-json", "--disable-slash-commands"]
        if self.model:
            cmd += ["--model", self.model]
        if self.mode:
            cmd += ["--mode", self.mode]
        return cmd

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Run ``agy`` and stream the answer.

        Args:
            messages: Full message list; flattened into one prompt.
            temperature: Ignored (not exposed by the CLI).
            max_tokens: Ignored (not exposed by the CLI).

        Yields:
            Text chunks.

        Raises:
            InvalidRequestError: If the prompt is too long for a command line.
            LLMError: On timeout, authentication failure, a failed run or a non-zero exit.
        """
        if temperature is not None or max_tokens is not None:
            logger.debug("antigravity ignores temperature/max_tokens")
        system, turns = split_system(messages)
        prompt = render_prompt(turns)
        if system:
            prompt = f"<system>\n{system}\n</system>\n{prompt}"
        if len(prompt) > _MAX_PROMPT_CHARS:
            raise InvalidRequestError(
                f"prompt is {len(prompt)} characters; agy takes it on the command line "
                f"(limit {_MAX_PROMPT_CHARS}). Use another provider for long prompts."
            )
        with tempfile.TemporaryDirectory(prefix="pyllmrouter-agy-") as workdir:
            try:
                yield from _parse_events(
                    stream_process(
                        self._command(prompt), label="agy", timeout=self.timeout, env=os.environ, cwd=workdir
                    )
                )
            except CliError as exc:
                if _AUTH_HINT.search(exc.stderr):
                    # never echo stderr here: it carries an OAuth URL
                    raise LLMError(
                        "agy is not signed in (authentication required): run `agy` once and finish the browser sign-in"
                    ) from exc
                raise


class _AnswerAssembler:
    """Assemble the answer from agy ``stream-json`` events.

    ``agent_response`` steps carry ``text_delta`` fragments. ``ACTIVE`` fragments stream
    immediately; a ``DONE`` fragment after earlier ones is *held back* because the docs do not
    say whether it repeats the whole text or only the remainder. The final ``result.response``
    is authoritative: whatever it contains beyond what was already streamed is emitted last.
    """

    def __init__(self) -> None:
        """Start with nothing streamed."""
        self.streamed = ""
        self.result: dict[str, Any] | None = None
        self._active_steps: set[object] = set()
        self._held: list[str] = []

    def feed(self, event: dict[str, Any]) -> str:
        """Consume one event.

        Args:
            event: A decoded NDJSON event.

        Returns:
            Text to emit now (possibly empty).
        """
        kind = event.get("event")
        if kind == "result":
            self.result = event.get("result") or {}
            return ""
        if kind != "step_update":
            return ""
        update = event.get("step_update") or {}
        delta = update.get("text_delta")
        if update.get("step_type") != "agent_response" or not isinstance(delta, str) or not delta:
            return ""
        step = update.get("step_index")
        if update.get("state") == "DONE" and step in self._active_steps:
            self._held.append(delta)
            return ""
        self._active_steps.add(step)
        self.streamed += delta
        return delta

    def finish(self) -> str:
        """Reconcile with the final ``result`` event.

        Returns:
            The not-yet-emitted tail of the answer (possibly empty).

        Raises:
            LLMError: If the run reported a failure status.
        """
        if self.result is None:  # no result event: trust the stream, plus a held final fragment
            return "" if self.streamed else "".join(self._held)
        status = self.result.get("status")
        if status != _SUCCESS:
            raise LLMError(f"agy run failed (status={status}): {self.result.get('error') or 'no error message'}")
        response = self.result.get("response")
        if not isinstance(response, str):
            return ""
        if response.startswith(self.streamed):
            return response[len(self.streamed) :]
        logger.warning("agy: streamed text differs from result.response; keeping the streamed text")
        return ""


def _lines(text_chunks: Iterator[str]) -> Iterator[str]:
    """Re-split decoded chunks into lines.

    Args:
        text_chunks: Decoded stdout chunks.

    Yields:
        One line at a time (without the newline).
    """
    buffer = ""
    for chunk in text_chunks:
        buffer += chunk
        while (newline := buffer.find("\n")) >= 0:
            line, buffer = buffer[:newline], buffer[newline + 1 :]
            yield line
    if buffer.strip():
        yield buffer


def _parse_events(text_chunks: Iterator[str]) -> Iterator[str]:
    """Turn agy's ``stream-json`` NDJSON into answer text.

    Non-JSON output before any JSON event is passed through as plain text (older CLI builds).

    Args:
        text_chunks: Decoded stdout chunks from the process.

    Yields:
        Answer text.
    """
    assembler = _AnswerAssembler()
    saw_json = False
    for raw in _lines(text_chunks):
        line = raw.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            if not saw_json:
                yield raw + "\n"
            else:
                logger.debug("agy: ignoring non-JSON line %r", line[:80])
            continue
        if isinstance(event, dict):
            saw_json = True
            text = assembler.feed(event)
            if text:
                yield text
    if saw_json:
        tail = assembler.finish()
        if tail:
            yield tail
