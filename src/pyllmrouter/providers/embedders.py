"""Embedding backends: Ollama, llama.cpp (``/v1/embeddings``) and the Gemini API.

Environment:
    OLLAMA_EMBED_MODEL: Ollama embedding model (default ``nomic-embed-text``).
    LLAMACPP_EMBED_SERVER: llama-server started for embeddings (default: ``LLAMACPP_SERVER`` or ``http://localhost:8080``).
    LLAMACPP_EMBED_MODEL: Model name sent to that server (optional).
    GEMINI_EMBED_MODEL: Gemini embedding model (default ``gemini-embedding-001``).
"""

from __future__ import annotations

import logging
from typing import ClassVar

import httpx

from pyllmrouter._util import getenv_first, module_available, require_module
from pyllmrouter.base import Provider, ProviderStatus
from pyllmrouter.embeddings import BaseEmbedder, Vector
from pyllmrouter.errors import LLMError, ProviderUnavailableError, TransientLLMError
from pyllmrouter.providers.gemini_api import KEY_ENV as GEMINI_KEY_ENV
from pyllmrouter.providers.llamacpp import DEFAULT_SERVER as LLAMACPP_DEFAULT_SERVER, _auth_headers, server_health
from pyllmrouter.providers.ollama import ollama_server_url

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_S = 2.0
_REQUEST_TIMEOUT_S = 600.0
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


def _pulled(model: str, names: list[str]) -> bool:
    """Tell whether an Ollama model is available locally.

    Args:
        model: Requested model (``"qwen3-embedding:4b"`` or a bare name meaning ``:latest``).
        names: Names reported by ``/api/tags``.

    Returns:
        True if the model is pulled.
    """
    if model in names:
        return True
    return ":" not in model and f"{model}:latest" in names


class OllamaEmbedder(BaseEmbedder):
    """Embeddings from a local Ollama server.

    Attributes:
        base_url: Ollama server URL.
        timeout: Per-request timeout in seconds.
    """

    provider: ClassVar[Provider] = Provider.OLLAMA
    extra: ClassVar[str] = "ollama"
    default_model: ClassVar[str] = "nomic-embed-text"
    model_env: ClassVar[tuple[str, ...]] = ("OLLAMA_EMBED_MODEL",)
    default_batch_size: ClassVar[int] = 32

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        *,
        batch_size: int | None = None,
        timeout: float = _REQUEST_TIMEOUT_S,
    ) -> None:
        """Create the embedder.

        Args:
            model: Embedding model tag; blank uses ``OLLAMA_EMBED_MODEL`` then the default.
            base_url: Server URL; blank uses ``OLLAMA_SERVER`` / ``OLLAMA_HOST`` then localhost.
            batch_size: Texts per request.
            timeout: Per-request timeout in seconds.
        """
        super().__init__(model, batch_size=batch_size)
        self.base_url = (base_url or "").strip().rstrip("/") or ollama_server_url()
        self.timeout = timeout

    @classmethod
    def check_available(cls, model: str | None = None) -> ProviderStatus:
        """Probe: ``ollama`` installed, server reachable and the embedding model pulled.

        Args:
            model: Model that will be used; ``None`` = ``OLLAMA_EMBED_MODEL`` or the default.

        Returns:
            The probe result.
        """
        if not module_available("ollama"):
            return ProviderStatus(cls.provider, False, "ollama not installed (pip install 'pyllmrouter[ollama]')")
        wanted = (model or "").strip() or getenv_first(*cls.model_env) or cls.default_model
        url = ollama_server_url()
        try:
            response = httpx.get(f"{url}/api/tags", timeout=_PROBE_TIMEOUT_S)
            response.raise_for_status()
            names = [str(m.get("name", "")) for m in response.json().get("models", [])]
        except (httpx.HTTPError, ValueError) as exc:
            return ProviderStatus(cls.provider, False, f"server {url} not reachable ({type(exc).__name__})")
        if not _pulled(wanted, names):
            return ProviderStatus(
                cls.provider, False, f"server {url} reachable but model '{wanted}' is not pulled (ollama pull {wanted})"
            )
        return ProviderStatus(cls.provider, True, f"server {url} reachable, model '{wanted}' pulled")

    def _embed_batch(self, texts: list[str]) -> list[Vector]:
        """Call ``ollama.Client.embed`` for one batch.

        Args:
            texts: Non-blank texts.

        Returns:
            One vector per text.

        HTTP 429/5xx and connection failures raise ``TransientLLMError``; other errors raise ``LLMError``.
        """
        require_module("ollama", self.extra)
        import ollama

        client = ollama.Client(host=self.base_url, timeout=self.timeout)
        try:
            return [list(v) for v in client.embed(model=self.model, input=texts).embeddings]
        except ollama.ResponseError as exc:
            error_type = TransientLLMError if exc.status_code in _RETRYABLE_STATUS else LLMError
            raise error_type(f"Ollama HTTP {exc.status_code}: {exc.error}") from exc
        except (ConnectionError, httpx.TransportError) as exc:
            raise TransientLLMError(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc


class LlamaCppEmbedder(BaseEmbedder):
    """Embeddings from a llama.cpp ``llama-server`` started with ``--embeddings`` (``/v1/embeddings``).

    Start it with a dedicated embedding model, e.g.
    ``llama-server -m embedding-model.gguf --embeddings --port 8081``.

    Attributes:
        base_url: Server URL.
        timeout: Per-request timeout in seconds.
    """

    provider: ClassVar[Provider] = Provider.LLAMACPP
    default_model: ClassVar[str] = "default"
    model_env: ClassVar[tuple[str, ...]] = ("LLAMACPP_EMBED_MODEL",)
    default_batch_size: ClassVar[int] = 32

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        *,
        batch_size: int | None = None,
        timeout: float = _REQUEST_TIMEOUT_S,
    ) -> None:
        """Create the embedder.

        Args:
            model: Model name sent in the request (llama-server serves a single model).
            base_url: Server URL; blank uses ``LLAMACPP_EMBED_SERVER`` / ``LLAMACPP_SERVER`` then localhost:8080.
            batch_size: Texts per request.
            timeout: Per-request timeout in seconds.
        """
        super().__init__(model, batch_size=batch_size)
        self.base_url = (base_url or "").strip().rstrip("/") or _embed_server_url()
        self.timeout = timeout

    @classmethod
    def check_available(cls, model: str | None = None) -> ProviderStatus:
        """Probe: the embedding server answers ``/health`` with 200.

        Args:
            model: Ignored (llama-server serves a single model).

        Returns:
            The probe result.
        """
        del model  # a llama-server serves a single model
        ready, detail = server_health(_embed_server_url())
        return ProviderStatus(cls.provider, ready, detail)

    def _embed_batch(self, texts: list[str]) -> list[Vector]:
        """POST one batch to ``/v1/embeddings``.

        Args:
            texts: Non-blank texts.

        Returns:
            One vector per text, ordered by the response ``index``.

        HTTP 429/5xx and connection failures raise ``TransientLLMError``; other errors raise ``LLMError``.
        """
        url = f"{self.base_url}/v1/embeddings"
        try:
            response = httpx.post(
                url, json={"input": texts, "model": self.model}, headers=_auth_headers(), timeout=self.timeout
            )
        except httpx.TransportError as exc:
            raise TransientLLMError(f"Cannot reach llama-server at {self.base_url}: {exc}") from exc
        if response.status_code >= 400:
            error_type = TransientLLMError if response.status_code in _RETRYABLE_STATUS else LLMError
            raise error_type(f"llama-server HTTP {response.status_code}: {response.text.strip()[:300]}")
        try:
            data = sorted(response.json()["data"], key=lambda item: item.get("index", 0))
            return [list(item["embedding"]) for item in data]
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMError(
                "llama-server returned an unexpected /v1/embeddings answer (was it started with --embeddings?)"
            ) from exc


def _embed_server_url() -> str:
    """Resolve the llama-server URL used for embeddings.

    Returns:
        ``LLAMACPP_EMBED_SERVER``, else ``LLAMACPP_SERVER``, else the default; without trailing slash.
    """
    url = getenv_first("LLAMACPP_EMBED_SERVER", "LLAMACPP_SERVER") or LLAMACPP_DEFAULT_SERVER
    if "://" not in url:
        url = f"http://{url}"
    return url.rstrip("/")


class GeminiEmbedder(BaseEmbedder):
    """Embeddings from the Gemini API (``google-genai``).

    Attributes:
        api_key: Key from ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``).
        task_type: Optional Gemini task type (``"RETRIEVAL_DOCUMENT"``, ``"SEMANTIC_SIMILARITY"``, ...).
        output_dimensionality: Optional reduced vector size.
    """

    provider: ClassVar[Provider] = Provider.GEMINI
    extra: ClassVar[str] = "gemini"
    default_model: ClassVar[str] = "gemini-embedding-001"
    model_env: ClassVar[tuple[str, ...]] = ("GEMINI_EMBED_MODEL",)
    default_batch_size: ClassVar[int] = 100  # the API accepts at most 100 texts per request

    def __init__(
        self,
        model: str | None = None,
        *,
        batch_size: int | None = None,
        task_type: str | None = None,
        output_dimensionality: int | None = None,
    ) -> None:
        """Create the embedder, failing fast when no key is configured.

        Args:
            model: Embedding model id; blank uses ``GEMINI_EMBED_MODEL`` then the default.
            batch_size: Texts per request (max 100).
            task_type: Optional Gemini embedding task type.
            output_dimensionality: Optional reduced dimension.

        Raises:
            ProviderUnavailableError: If no API key variable is set.
        """
        super().__init__(model, batch_size=batch_size)
        key = getenv_first(*GEMINI_KEY_ENV)
        if not key:
            raise ProviderUnavailableError("GEMINI_API_KEY environment variable is not set")
        self.api_key: str = key
        self.task_type = task_type
        self.output_dimensionality = output_dimensionality

    @classmethod
    def check_available(cls, model: str | None = None) -> ProviderStatus:
        """Probe: API key set and ``google-genai`` installed.

        Args:
            model: Ignored (not checked without a request).

        Returns:
            The probe result.
        """
        del model  # existence of the model is only known to the API
        if not getenv_first(*GEMINI_KEY_ENV):
            return ProviderStatus(cls.provider, False, "GEMINI_API_KEY is not set")
        if not module_available("google.genai"):
            return ProviderStatus(cls.provider, False, "google-genai not installed (pip install 'pyllmrouter[gemini]')")
        return ProviderStatus(cls.provider, True, "GEMINI_API_KEY is set")

    def _embed_batch(self, texts: list[str]) -> list[Vector]:
        """Call ``models.embed_content`` for one batch.

        Args:
            texts: Non-blank texts.

        Returns:
            One vector per text.

        HTTP 429/5xx raise ``TransientLLMError``; other API errors raise ``LLMError``.
        """
        require_module("google.genai", self.extra)
        from google import genai
        from google.genai import errors as genai_errors, types

        config = types.EmbedContentConfig(task_type=self.task_type, output_dimensionality=self.output_dimensionality)
        client = genai.Client(
            api_key=self.api_key, http_options=types.HttpOptions(timeout=int(_REQUEST_TIMEOUT_S * 1000))
        )
        try:
            response = client.models.embed_content(model=self.model, contents=texts, config=config)
        except genai_errors.APIError as exc:
            error_type = TransientLLMError if exc.code in _RETRYABLE_STATUS else LLMError
            raise error_type(f"Gemini API error {exc.code}: {exc.message}") from exc
        return [list(e.values or []) for e in response.embeddings or []]
