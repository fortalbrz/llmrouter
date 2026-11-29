"""Gemini through the Gemini CLI, signed in with a personal Google account (OAuth).

The CLI is driven non-interactively through :mod:`subprocess`: the prompt goes to the
CLI's standard input and ``-p`` switches it to headless mode. This is meant for local,
personal automation. ``temperature`` and ``max_tokens`` are not exposed by the CLI and
are ignored.

Environment:
    GEMINI_CLI_PATH: Executable name or path (default ``gemini``). Point it at a
        compatible binary if Google renames the CLI.
    GEMINI_CLI_TIMEOUT: Seconds before the process is killed (default 600).
    GEMINI_CLI_HOME: Alternative home directory holding ``.gemini/oauth_creds.json``.
"""

from __future__ import annotations

import codecs
import logging
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, ClassVar, cast

from llmrouter._util import find_executable, getenv_first
from llmrouter.base import BaseChat, Message, Provider, ProviderStatus, render_prompt, split_system
from llmrouter.errors import LLMError, ProviderUnavailableError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from io import BufferedReader

logger = logging.getLogger(__name__)

_STDIN_INSTRUCTION = "Follow the instructions provided on standard input and reply with the answer only."
_API_KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI")
_DEFAULT_TIMEOUT_S = 600.0
_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*")


def _gemini_executable() -> str | None:
    """Resolve the Gemini CLI executable.

    Returns:
        Path to the executable, or ``None``.
    """
    return find_executable(os.environ.get("GEMINI_CLI_PATH"), "gemini")


def _oauth_credentials_path() -> Path:
    """Locate the cached OAuth credentials written by ``gemini`` on first login.

    Returns:
        Path of ``oauth_creds.json`` (may not exist).
    """
    home = Path(getenv_first("GEMINI_CLI_HOME") or Path.home())
    return home / ".gemini" / "oauth_creds.json"


class GeminiCliChat(BaseChat):
    """Gemini CLI subprocess backend (priority 5)."""

    provider: ClassVar[Provider] = Provider.GEMINI_CLI
    default_model: ClassVar[str] = ""  # empty -> the CLI's own default model
    model_env: ClassVar[tuple[str, ...]] = ("GEMINI_CLI_MODEL",)

    def __init__(self, model: str | None = None, *, timeout: float | None = None) -> None:
        """Create the chat, failing fast when the CLI is not installed.

        Args:
            model: Optional model passed to ``gemini -m``; blank uses the CLI default.
            timeout: Seconds before the CLI is killed; ``None`` uses ``GEMINI_CLI_TIMEOUT`` or 600.

        Raises:
            ProviderUnavailableError: If no Gemini CLI executable is found.
        """
        super().__init__(model)
        # The executable may be a Windows .cmd shim, so keep shell metacharacters out of argv.
        if self.model and not _MODEL_RE.fullmatch(self.model):
            raise ProviderUnavailableError(f"Invalid Gemini CLI model name: {self.model!r}")
        self.executable = _gemini_executable()
        if not self.executable:
            raise ProviderUnavailableError(
                "Gemini CLI not found on PATH (npm i -g @google/gemini-cli, or set GEMINI_CLI_PATH)"
            )
        self.timeout = timeout or float(getenv_first("GEMINI_CLI_TIMEOUT") or _DEFAULT_TIMEOUT_S)

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: CLI installed and an OAuth login cached.

        Returns:
            The probe result.
        """
        exe = _gemini_executable()
        if not exe:
            return ProviderStatus(cls.provider, False, "gemini CLI not found on PATH (set GEMINI_CLI_PATH)")
        creds = _oauth_credentials_path()
        if not creds.is_file():
            return ProviderStatus(cls.provider, False, f"gemini CLI found ({exe}) but not signed in (run: gemini)")
        return ProviderStatus(cls.provider, True, f"gemini CLI signed in ({exe})")

    def _command(self) -> list[str]:
        """Build the argv for one headless invocation.

        Returns:
            Argument vector (the prompt itself is sent on stdin).
        """
        cmd = [self.executable or "gemini", "-p", _STDIN_INSTRUCTION]
        if self.model:
            cmd += ["-m", self.model]
        return cmd

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Run the CLI and stream its standard output.

        Args:
            messages: Full message list; flattened into one stdin prompt.
            temperature: Ignored (not exposed by the CLI).
            max_tokens: Ignored (not exposed by the CLI).

        Yields:
            Text chunks as the CLI prints them.

        Raises:
            LLMError: On timeout or a non-zero exit status.
        """
        if temperature is not None or max_tokens is not None:
            logger.debug("gemini-cli ignores temperature/max_tokens")
        system, turns = split_system(messages)
        prompt = render_prompt(turns)
        if system:
            prompt = f"<system>\n{system}\n</system>\n{prompt}"
        # OAuth is the point of this backend: keep API-key variables out of the child process.
        env = {k: v for k, v in os.environ.items() if k not in _API_KEY_VARS}

        with tempfile.TemporaryFile() as stderr_file:
            proc = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true] - argv list, no shell; prompt travels on stdin
                self._command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                env=env,
            )
            timed_out = threading.Event()

            def _kill() -> None:
                timed_out.set()
                proc.kill()

            timer = threading.Timer(self.timeout, _kill)
            timer.start()
            try:
                stdin = cast("BinaryIO", proc.stdin)  # PIPE guarantees both streams exist
                stdout = cast("BufferedReader", proc.stdout)
                stdin.write(prompt.encode("utf-8"))
                stdin.close()
                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                while chunk := stdout.read1(4096):
                    text = decoder.decode(chunk)
                    if text:
                        yield text
                tail = decoder.decode(b"", final=True)
                if tail:
                    yield tail
                code = proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if timed_out.is_set():
                raise LLMError(f"Gemini CLI timed out after {self.timeout:.0f}s")
            if code != 0:
                stderr_file.seek(0)
                detail = stderr_file.read().decode("utf-8", errors="replace").strip()[-500:]
                raise LLMError(f"Gemini CLI exited with status {code}: {detail}")
