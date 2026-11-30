"""Provider-independent text embeddings.

Same philosophy as :mod:`pyllmrouter.base`: a backend implements only :meth:`BaseEmbedder._embed_batch`
and :meth:`BaseEmbedder.check_available`; batching, validation, retries, error normalisation and the
async API live here, once.

Only some providers can embed text: **gemini**, **ollama** and **llamacpp**. Claude, Codex and
Antigravity have no embeddings API (use :func:`pyllmrouter.registry.embedding_provider_names` to list
the capable ones).

Concurrency: an embedder holds no per-call state, so one instance may be shared freely between
threads and tasks and calls run in parallel (unlike a chat, there is no conversation to protect).

Vectors from different providers or models are **not comparable** (different spaces and
dimensions). Persist :attr:`BaseEmbedder.signature` next to stored vectors and re-index when it changes.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from pyllmrouter import base
from pyllmrouter.base import Provider, ProviderStatus
from pyllmrouter.errors import InvalidRequestError, LLMError, TransientLLMError

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

logger = logging.getLogger(__name__)

Vector = list[float]
"""One embedding vector."""


class BaseEmbedder(ABC):
    """Text-embedding session over one backend (thread-safe, async-capable).

    Attributes:
        provider: Canonical provider identifier of this backend.
        extra: Name of the pip extra that installs the backend's SDK ("" if none).
        default_model: Embedding model used when none is given and no environment override exists.
        model_env: Environment variables consulted (in order) for the model name.
        default_batch_size: Texts per backend request.
        model: Effective embedding model name.
        batch_size: Texts per backend request for this instance.
        max_retries: Retries for :class:`TransientLLMError` (no partial output exists, so retrying is always safe).
        retry_backoff: Base delay in seconds; attempt *n* waits ``retry_backoff * 2**n`` plus jitter.
    """

    provider: ClassVar[Provider]
    extra: ClassVar[str] = ""
    default_model: ClassVar[str] = ""
    model_env: ClassVar[tuple[str, ...]] = ()
    default_batch_size: ClassVar[int] = 64

    def __init__(self, model: str | None = None, *, batch_size: int | None = None) -> None:
        """Create the embedder.

        Args:
            model: Embedding model. ``None``/blank falls back to ``model_env`` then ``default_model``.
            batch_size: Texts per request; ``None`` uses ``default_batch_size``.

        Raises:
            InvalidRequestError: If ``batch_size`` is not a positive integer.
        """
        from pyllmrouter._util import getenv_first

        self.model: str = (model or "").strip() or getenv_first(*self.model_env) or self.default_model
        if batch_size is not None and (
            isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
        ):
            raise InvalidRequestError("batch_size must be a positive integer")
        self.batch_size: int = batch_size or self.default_batch_size
        self.max_retries: int = 2
        self.retry_backoff: float = 0.5

    # ------------------------------------------------------------------ contract
    @classmethod
    @abstractmethod
    def check_available(cls, model: str | None = None) -> ProviderStatus:
        """Probe availability cheaply, without computing any embedding.

        Args:
            model: Model that will be used (so the probe can check it exists); ``None`` = env/default.

        Returns:
            A :class:`ProviderStatus` explaining whether the backend is usable.
        """

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> list[Vector]:
        """Embed one batch (already validated and sized to ``batch_size``).

        Implementations must be re-entrant (no per-call state on ``self``). Raise
        :class:`TransientLLMError` for retryable failures; any other exception is wrapped in :class:`LLMError`.

        Args:
            texts: Non-blank texts.

        Returns:
            One vector per text, in order.
        """

    # ------------------------------------------------------------------ public API
    @property
    def signature(self) -> str:
        """Identify the embedding space (``"ollama:qwen3-embedding:4b"``).

        Returns:
            ``provider:model``; store it with persisted vectors and re-index when it changes.
        """
        return f"{self.provider.value}:{self.model}"

    def embed(self, texts: Iterable[str]) -> list[Vector]:
        """Embed several texts.

        Args:
            texts: Texts to embed (each a non-blank string). An empty sequence returns ``[]``.

        Returns:
            One vector per text, in order. All vectors have the same dimension.

        Raises ``InvalidRequestError`` for a non-string or blank text and ``LLMError`` if the backend
        fails or returns malformed data.
        """
        items = self._validate(texts)
        vectors: list[Vector] = []
        for batch in self._batches(items):
            vectors.extend(self._embed_with_retries(batch))
        dimensions = {len(v) for v in vectors}
        if len(dimensions) > 1:
            raise LLMError(f"{self.provider.value} returned vectors of different dimensions: {sorted(dimensions)}")
        return vectors

    def embed_one(self, text: str) -> Vector:
        """Embed a single text.

        Args:
            text: A non-blank string.

        Returns:
            Its vector.
        """
        return self.embed([text])[0]

    async def aembed(self, texts: Iterable[str]) -> list[Vector]:
        """Async variant of :meth:`embed` (runs on a worker thread; never blocks the event loop).

        Args:
            texts: Texts to embed.

        Returns:
            One vector per text, in order.
        """
        return await asyncio.to_thread(self.embed, list(texts))

    def verify_connection(self) -> bool:
        """Check that the backend answers a minimal live request (embeds one word).

        Returns:
            True on success; False (and a debug log) on any failure.
        """
        try:
            return bool(self.embed(["ok"])[0])
        except Exception:
            logger.debug("embedder verification failed for %s", self.provider.value, exc_info=True)
            return False

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _validate(texts: object) -> list[str]:
        """Check the input and normalise it to a list.

        Args:
            texts: Candidate input.

        Returns:
            The texts as a list.

        Raises:
            InvalidRequestError: If ``texts`` is a bare string or contains a non-string or blank item.
        """
        if isinstance(texts, str | bytes) or not hasattr(texts, "__iter__"):
            raise InvalidRequestError("texts must be a sequence of strings (use embed_one for a single text)")
        items = list(texts)  # type: ignore[call-overload]
        for index, text in enumerate(items):
            if not isinstance(text, str) or not text.strip():
                raise InvalidRequestError(f"texts[{index}] must be a non-empty string")
        return items

    def _batches(self, items: list[str]) -> Iterator[list[str]]:
        """Split ``items`` into request-sized batches.

        Args:
            items: Validated texts.

        Yields:
            Lists of at most ``batch_size`` texts.
        """
        for start in range(0, len(items), self.batch_size):
            yield items[start : start + self.batch_size]

    def _embed_with_retries(self, batch: list[str]) -> list[Vector]:
        """Embed one batch, retrying transient failures and checking the answer's shape.

        Args:
            batch: Texts of this request.

        Returns:
            Validated vectors, one per text.

        Raises:
            LLMError: On a final failure or malformed answer.
        """
        attempt = 0
        while True:
            try:
                vectors = self._embed_batch(batch)
            except TransientLLMError as exc:
                if attempt >= self.max_retries:
                    raise
                delay = self.retry_backoff * (2**attempt) + random.uniform(0, self.retry_backoff / 2)  # ruff: ignore[suspicious-non-cryptographic-random-usage]
                attempt += 1
                logger.warning(
                    "%s embeddings: transient failure (%s); retry %d/%d in %.2fs",
                    self.provider.value, exc, attempt, self.max_retries, delay,
                )  # fmt: skip
                base._sleep(delay)
                continue
            except LLMError:
                raise
            except Exception as exc:
                raise LLMError(f"{self.provider.value} embedding request failed: {exc}") from exc
            return self._check(vectors, len(batch))

    def _check(self, vectors: object, expected: int) -> list[Vector]:
        """Validate a backend answer.

        Args:
            vectors: Raw backend result.
            expected: Number of texts that were sent.

        Returns:
            The vectors as lists of floats.

        Raises:
            LLMError: If the count differs, a vector is empty, or a value is not a finite number.
        """
        rows = list(vectors) if isinstance(vectors, list | tuple) else []
        if len(rows) != expected:
            raise LLMError(f"{self.provider.value} returned {len(rows)} embeddings for {expected} texts")
        checked: list[Vector] = []
        for row in rows:
            vector = [float(x) for x in row] if row is not None else []
            if not vector or not all(math.isfinite(x) for x in vector):
                raise LLMError(f"{self.provider.value} returned an empty or non-finite embedding")
            checked.append(vector)
        return checked

    def __repr__(self) -> str:
        """Return an unambiguous representation (never includes credentials)."""
        return f"{type(self).__name__}(model={self.model!r}, batch_size={self.batch_size})"
