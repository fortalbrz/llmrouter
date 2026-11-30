"""Local models through a llama.cpp ``llama-server`` (OpenAI-compatible HTTP API).

Start the server with the ``--jinja`` option so the model's own Jinja chat template is
applied (required for correct role formatting and tool/reasoning templates)::

    llama-server -m model.gguf --port 8080 --jinja

or let :class:`LlamaCppServer` do it for you.

Environment:
    LLAMACPP_SERVER: Base URL (default ``http://localhost:8080``).
    LLAMACPP_MODEL: Model name reported to the server (optional; llama-server serves one model).
    LLAMACPP_API_KEY: Bearer token when the server was started with ``--api-key``.
    LLAMACPP_CLI_PATH: Path of the ``llama-server`` executable (for :class:`LlamaCppServer`).
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any, ClassVar

import httpx

from pyllmrouter._util import find_executable, getenv_first
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus
from pyllmrouter.errors import LLMError, ProviderUnavailableError, TransientLLMError

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from types import TracebackType

logger = logging.getLogger(__name__)

DEFAULT_SERVER = "http://localhost:8080"
_PROBE_TIMEOUT_S = 2.0
_REQUEST_TIMEOUT_S = 1200.0
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


def llamacpp_server_url() -> str:
    """Resolve the llama-server base URL from the environment.

    Returns:
        URL without a trailing slash.
    """
    url = getenv_first("LLAMACPP_SERVER") or DEFAULT_SERVER
    if "://" not in url:
        url = f"http://{url}"
    return url.rstrip("/")


def _auth_headers() -> dict[str, str]:
    """Build the optional bearer header.

    Returns:
        Headers dict (empty when no key is configured).
    """
    key = getenv_first("LLAMACPP_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def server_health(base_url: str) -> tuple[bool, str]:
    """Query ``GET /health`` of a llama-server.

    Args:
        base_url: Server base URL.

    Returns:
        ``(ready, detail)``; ``ready`` is False while the model is still loading.
    """
    try:
        response = httpx.get(f"{base_url}/health", headers=_auth_headers(), timeout=_PROBE_TIMEOUT_S)
    except httpx.HTTPError as exc:
        return False, f"server {base_url} not reachable ({type(exc).__name__})"
    if response.status_code == 200:
        return True, f"server {base_url} is ready"
    if response.status_code == 503:
        return False, f"server {base_url} is still loading the model"
    return False, f"server {base_url} answered HTTP {response.status_code}"


class LlamaCppChat(BaseChat):
    """llama.cpp server backend (priority 7).

    Attributes:
        base_url: llama-server URL.
        chat_template_kwargs: Extra variables for the Jinja chat template (e.g. ``{"enable_thinking": False}``).
    """

    provider: ClassVar[Provider] = Provider.LLAMACPP
    default_model: ClassVar[str] = "default"
    model_env: ClassVar[tuple[str, ...]] = ("LLAMACPP_MODEL",)

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        *,
        chat_template_kwargs: dict[str, Any] | None = None,
        timeout: float = _REQUEST_TIMEOUT_S,
    ) -> None:
        """Create the chat.

        Args:
            model: Model name sent in the request (llama-server serves a single model).
            base_url: Server URL; blank uses ``LLAMACPP_SERVER`` then localhost:8080.
            chat_template_kwargs: Extra Jinja template variables (needs ``--jinja`` on the server).
            timeout: Per-request timeout in seconds.
        """
        super().__init__(model)
        self.base_url = (base_url or "").strip().rstrip("/") or llamacpp_server_url()
        self.chat_template_kwargs = chat_template_kwargs
        self.timeout = timeout

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: llama-server answers ``/health`` with 200.

        Returns:
            The probe result.
        """
        ready, detail = server_health(llamacpp_server_url())
        return ProviderStatus(cls.provider, ready, detail)

    def verify_connection(self) -> bool:
        """Check the server is up and the model loaded (no tokens are generated).

        Returns:
            True when ``/health`` reports ready.
        """
        return server_health(self.base_url)[0]

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Stream ``POST /v1/chat/completions`` server-sent events.

        Args:
            messages: Full message list (system role is native).
            temperature: Sampling temperature, or ``None`` for the server default.
            max_tokens: ``max_tokens``, or ``None`` for the server default.

        Yields:
            Text chunks.

        HTTP 429/5xx and connection failures raise ``TransientLLMError`` (retried before the first
        chunk); other error statuses raise ``LLMError``.
        """
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "stream": True}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs

        url = f"{self.base_url}/v1/chat/completions"
        try:
            with httpx.stream("POST", url, json=payload, headers=_auth_headers(), timeout=self.timeout) as response:
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace").strip()[:500]
                    error_type = TransientLLMError if response.status_code in _RETRYABLE_STATUS else LLMError
                    raise error_type(f"llama-server HTTP {response.status_code}: {body}")
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        choices = json.loads(data).get("choices") or [{}]
                    except json.JSONDecodeError:
                        continue
                    yield (choices[0].get("delta") or {}).get("content") or ""
        except httpx.TransportError as exc:
            raise TransientLLMError(f"Cannot reach llama-server at {self.base_url}: {exc}") from exc


class LlamaCppServer:
    """Launch and supervise a local ``llama-server`` process (with ``--jinja`` by default).

    Example:
        >>> with LlamaCppServer("model.gguf", port=8080) as server:  # doctest: +SKIP
        ...     chat = LlamaCppChat(base_url=server.base_url)

    Attributes:
        model_path: GGUF file to load (or ``None`` when ``extra_args`` supplies ``-hf``).
        host: Bind address.
        port: Listening port.
        jinja: Pass ``--jinja`` (use the model's Jinja chat template). Default True. Recent llama.cpp builds
            enable it by default; to switch it *off* there, leave this False and add ``--no-jinja`` to ``extra_args``.
        extra_args: Additional ``llama-server`` arguments (``-c 8192``, ``-ngl 99``, ...).
        startup_timeout: Seconds to wait for ``/health`` to turn ready.
    """

    def __init__(
        self,
        model_path: str | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        jinja: bool = True,
        extra_args: Sequence[str] = (),
        executable: str | None = None,
        startup_timeout: float = 120.0,
    ) -> None:
        """Configure (but do not start) the server.

        Args:
            model_path: GGUF file to load; ``None`` when ``extra_args`` selects a model (``-hf repo``).
            host: Bind address.
            port: Listening port.
            jinja: Pass ``--jinja`` (see the class docstring for turning it off on recent builds).
            extra_args: Additional ``llama-server`` arguments.
            executable: ``llama-server`` path; blank uses ``LLAMACPP_CLI_PATH`` then ``PATH``.
            startup_timeout: Seconds to wait for readiness.
        """
        self.model_path = model_path
        self.host = host
        self.port = port
        self.jinja = jinja
        self.extra_args = tuple(extra_args)
        self.executable = executable
        self.startup_timeout = startup_timeout
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = threading.RLock()  # start/stop may be called from several threads

    @property
    def base_url(self) -> str:
        """Base URL clients should use.

        Returns:
            ``http://host:port``.
        """
        return f"http://{self.host}:{self.port}"

    def command(self) -> list[str]:
        """Build the ``llama-server`` argument vector.

        Returns:
            The argv list.

        Raises:
            ProviderUnavailableError: If the executable cannot be found.
        """
        exe = find_executable(self.executable, getenv_first("LLAMACPP_CLI_PATH"), "llama-server")
        if not exe:
            raise ProviderUnavailableError("llama-server not found (set LLAMACPP_CLI_PATH or add it to PATH)")
        cmd = [exe, "--host", self.host, "--port", str(self.port)]
        if self.model_path:
            cmd += ["-m", self.model_path]
        if self.jinja:
            cmd.append("--jinja")
        return [*cmd, *self.extra_args]

    def start(self) -> LlamaCppServer:
        """Start the process and block until ``/health`` is ready.

        Returns:
            ``self``, for chaining. Raises ``LLMError`` if the process exits early or is not ready in time.
        """
        with self._lock:
            return self._start_locked()

    def _start_locked(self) -> LlamaCppServer:
        """Start the process (caller holds the lifecycle lock).

        Returns:
            ``self``.

        Raises:
            LLMError: If the process exits early or does not become ready in time.
        """
        if self._process is not None:
            return self
        self._process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true] - argv list, no shell
            self.command(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                code = self._process.returncode
                self._process = None
                raise LLMError(f"llama-server exited early with status {code}")
            if server_health(self.base_url)[0]:
                return self
            time.sleep(0.5)
        self.stop()
        raise LLMError(f"llama-server was not ready after {self.startup_timeout:.0f}s")

    def stop(self) -> None:
        """Terminate the process (no-op when it is not running)."""
        with self._lock:
            process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def __enter__(self) -> LlamaCppServer:  # ruff: ignore[non-self-return-type] - typing.Self needs Python 3.11
        """Start the server.

        Returns:
            ``self``.
        """
        return self.start()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        """Stop the server."""
        self.stop()
