"""Local models through an Ollama server.

Environment:
    OLLAMA_SERVER / OLLAMA_HOST: Base URL (default ``http://localhost:11434``).
    OLLAMA_MODEL: Default model name.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

import httpx

from pyllmrouter._util import getenv_first, module_available, require_module
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus
from pyllmrouter.errors import LLMError, TransientLLMError

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

DEFAULT_SERVER = "http://localhost:11434"
_PROBE_TIMEOUT_S = 2.0
_REQUEST_TIMEOUT_S = 1200.0
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429})


def ollama_server_url() -> str:
    """Resolve the Ollama base URL from the environment.

    Returns:
        URL without a trailing slash.
    """
    url = getenv_first("OLLAMA_SERVER", "OLLAMA_HOST") or DEFAULT_SERVER
    if "://" not in url:
        url = f"http://{url}"
    return url.rstrip("/")


class OllamaChat(BaseChat):
    """Ollama backend (priority 6).

    Attributes:
        base_url: Ollama server URL.
    """

    provider: ClassVar[Provider] = Provider.OLLAMA
    extra: ClassVar[str] = "ollama"
    default_model: ClassVar[str] = "qwen3:8b"
    model_env: ClassVar[tuple[str, ...]] = ("OLLAMA_MODEL",)

    def __init__(
        self, model: str | None = None, base_url: str | None = None, *, timeout: float = _REQUEST_TIMEOUT_S
    ) -> None:
        """Create the chat.

        Args:
            model: Ollama model tag; blank uses ``OLLAMA_MODEL`` then the default.
            base_url: Server URL; blank uses ``OLLAMA_SERVER`` / ``OLLAMA_HOST`` then localhost.
            timeout: Per-request timeout in seconds.
        """
        super().__init__(model)
        self.base_url = (base_url or "").strip().rstrip("/") or ollama_server_url()
        self.timeout = timeout

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: ``ollama`` installed and the server answers ``/api/tags``.

        Returns:
            The probe result.
        """
        if not module_available("ollama"):
            return ProviderStatus(cls.provider, False, "ollama not installed (pip install 'pyllmrouter[ollama]')")
        url = ollama_server_url()
        try:
            response = httpx.get(f"{url}/api/tags", timeout=_PROBE_TIMEOUT_S)
            response.raise_for_status()
            count = len(response.json().get("models", []))
        except (httpx.HTTPError, ValueError) as exc:
            return ProviderStatus(cls.provider, False, f"server {url} not reachable ({type(exc).__name__})")
        return ProviderStatus(cls.provider, True, f"server {url} reachable, {count} model(s) pulled")

    def verify_connection(self) -> bool:
        """Check the server answers (no tokens are generated).

        Returns:
            True when ``list()`` succeeds.
        """
        try:
            require_module("ollama", self.extra)
            import ollama

            ollama.Client(host=self.base_url, timeout=_PROBE_TIMEOUT_S).list()
        except Exception:
            logger.debug("Ollama server check failed", exc_info=True)
            return False
        return True

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Stream the reply with ``ollama.Client.chat(stream=True)``.

        Args:
            messages: Full message list (system role is native to Ollama).
            temperature: Sampling temperature, or ``None`` for the model default.
            max_tokens: Mapped to ``num_predict``, or ``None`` for no cap.

        Yields:
            Text chunks.
        """
        require_module("ollama", self.extra)
        import ollama

        options: dict[str, float | int] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens:
            options["num_predict"] = max_tokens
        client = ollama.Client(host=self.base_url, timeout=self.timeout)
        try:
            for chunk in client.chat(model=self.model, messages=messages, stream=True, options=options):
                yield chunk.message.content or ""
        except ollama.ResponseError as exc:
            if exc.status_code in _RETRYABLE_STATUS or exc.status_code >= 500:
                raise TransientLLMError(f"Ollama HTTP {exc.status_code}: {exc.error}") from exc
            raise LLMError(f"Ollama HTTP {exc.status_code}: {exc.error}") from exc
        except (ConnectionError, httpx.TransportError) as exc:
            raise TransientLLMError(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc
