"""Run a CLI once and stream its standard output (internal; used by the CLI-based providers).

Design points: argv list and no shell, the prompt travels on stdin (or argv for CLIs that need
it), a hard timeout kills the process, closing the stream kills the child, and a failure keeps
the tail of stderr for the error message. Everything is per-call state, so concurrent use from
many threads is safe.
"""

from __future__ import annotations

import codecs
import logging
import subprocess
import tempfile
import threading
from typing import TYPE_CHECKING, BinaryIO, cast

from pyllmrouter.errors import LLMError

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence
    from io import BufferedReader

logger = logging.getLogger(__name__)

_READ_SIZE = 4096
_STDERR_TAIL = 500


class CliError(LLMError):
    """A CLI backend exited with a failure.

    Attributes:
        returncode: Exit status, or ``None`` when the process was killed by the timeout.
        stderr: Tail of the process's standard error (decoded, stripped).
        timed_out: True when the watchdog killed the process.
    """

    def __init__(self, message: str, *, returncode: int | None, stderr: str, timed_out: bool = False) -> None:
        """Create the error.

        Args:
            message: Human-readable message.
            returncode: Exit status or ``None``.
            stderr: Tail of standard error.
            timed_out: Whether the timeout fired.
        """
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr
        self.timed_out = timed_out


def stream_process(
    argv: Sequence[str],
    *,
    label: str,
    timeout: float,
    stdin_data: str | None = None,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
) -> Generator[str, None, None]:
    """Run ``argv`` and yield its decoded standard output as it arrives.

    Args:
        argv: Program and arguments (never interpreted by a shell).
        label: Human name used in error messages (``"Codex CLI"``).
        timeout: Seconds before the process is killed.
        stdin_data: Text written to stdin (then closed); ``None`` connects stdin to the null device.
        env: Environment for the child (``None`` inherits).
        cwd: Working directory for the child.

    Yields:
        Text chunks (incomplete lines possible; callers that need lines must buffer).

    Raises:
        CliError: On timeout or a non-zero exit status.
    """
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true] - argv list, no shell
            list(argv),
            stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            env=dict(env) if env is not None else None,
            cwd=cwd,
        )
        timed_out = threading.Event()

        def _kill() -> None:
            timed_out.set()
            proc.kill()

        timer = threading.Timer(timeout, _kill)
        timer.daemon = True
        timer.start()
        try:
            if stdin_data is not None:
                stdin = cast("BinaryIO", proc.stdin)
                try:
                    stdin.write(stdin_data.encode("utf-8"))
                    stdin.close()
                except (
                    OSError
                ):  # BrokenPipe / EINVAL on Windows: the child exited before reading; its status explains why
                    logger.debug("%s closed stdin early", label)
            stdout = cast("BufferedReader", proc.stdout)
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            while chunk := stdout.read1(_READ_SIZE):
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
        stderr_file.seek(0)
        detail = stderr_file.read().decode("utf-8", errors="replace").strip()[-_STDERR_TAIL:]
    if timed_out.is_set():
        raise CliError(f"{label} timed out after {timeout:.0f}s", returncode=None, stderr=detail, timed_out=True)
    if code != 0:
        raise CliError(f"{label} exited with status {code}: {detail}", returncode=code, stderr=detail)
