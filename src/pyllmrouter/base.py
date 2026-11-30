"""Provider-independent chat abstraction.

Every backend subclasses :class:`BaseChat` and implements only :meth:`BaseChat._stream`
and :meth:`BaseChat.check_available`. Conversation history, streaming bookkeeping, thread
safety, retries, error normalisation and the async API live here, once.

Concurrency contract
--------------------
* A chat instance is **safe to share between threads and tasks**: turns are serialised by a
  per-instance lock (other callers wait; history is never interleaved). For parallel
  throughput use one instance per worker.
* The lock is *not* re-entrant: starting or modifying a turn from the thread that still has
  one of its own streams open raises :class:`~pyllmrouter.errors.ChatBusyError` instead of
  deadlocking.
* Registry-level functions and class metadata hold no mutable shared state.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, ClassVar

from pyllmrouter.bridge import aiterate_sync
from pyllmrouter.errors import ChatBusyError, InvalidRequestError, LLMError, TransientLLMError

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator, Iterator

logger = logging.getLogger(__name__)

Message = dict[str, str]
"""One chat message: ``{"role": "system" | "user" | "assistant", "content": str}``."""

_sleep = time.sleep  # indirection so tests can run retries instantly


class Provider(str, Enum):
    """Canonical provider identifiers, declared in auto-detection priority order."""

    CLAUDE_AGENT_TOKEN = "claude-agent-token"
    CLAUDE_AGENT_LOGIN = "claude-agent-login"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    ANTIGRAVITY = "antigravity"
    CODEX = "codex"
    OLLAMA = "ollama"
    LLAMACPP = "llamacpp"

    def __str__(self) -> str:
        """Return the bare identifier (``"ollama"``), not ``"Provider.OLLAMA"``."""
        return self.value


@dataclass(frozen=True)
class ProviderStatus:
    """Result of a cheap, side-effect-free availability probe.

    Attributes:
        provider: The provider that was probed.
        available: True when the provider looks usable right now.
        detail: Human-readable reason (why it is usable, or what is missing).
    """

    provider: Provider
    available: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Serialise to a JSON-friendly dict.

        Returns:
            Mapping with ``provider``, ``available`` and ``detail``.
        """
        return {"provider": self.provider.value, "available": self.available, "detail": self.detail}


def split_system(messages: list[Message]) -> tuple[str, list[Message]]:
    """Separate the system prompt from the conversation turns.

    Args:
        messages: Full message list, optionally starting with a system message.

    Returns:
        ``(system_prompt, turns)``; the system prompt is ``""`` when absent.
    """
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    turns = [m for m in messages if m["role"] != "system"]
    return "\n\n".join(system_parts), turns


def render_prompt(turns: list[Message]) -> str:
    """Flatten conversation turns into one prompt for single-shot backends (CLIs, Agent SDK).

    A lone user message is returned verbatim. Longer conversations are rendered as a
    tagged transcript followed by an instruction to answer the last user turn.

    Args:
        turns: Conversation turns without any system message.

    Returns:
        The prompt text.
    """
    if len(turns) == 1:
        return turns[0]["content"]
    lines = ["<conversation>"]
    for turn in turns:
        speaker = "Assistant" if turn["role"] == "assistant" else "User"
        lines.append(f"<{speaker.lower()}>\n{turn['content']}\n</{speaker.lower()}>")
    lines.append("</conversation>")
    lines.append("Continue the conversation: write only the next Assistant reply to the last User message.")
    return "\n".join(lines)


class BaseChat(ABC):
    """Stateful chat session over one LLM backend (thread-safe, async-capable).

    Attributes:
        provider: Canonical provider identifier of this backend.
        extra: Name of the pip extra that installs the backend's SDK ("" if none).
        default_model: Model used when none is given and no environment override exists.
        model_env: Environment variables consulted (in order) for the model name.
        default_max_tokens: ``max_tokens`` used when the caller passes ``None`` (None = backend default).
        default_max_retries: Initial value of :attr:`max_retries`.
        model: Effective model name ("" means "let the backend pick").
        conversation_history: Messages exchanged so far, system message first when set.
        max_retries: Retries for :class:`TransientLLMError` raised before the first output chunk.
        retry_backoff: Base delay in seconds; attempt *n* waits ``retry_backoff * 2**n`` plus jitter.
    """

    provider: ClassVar[Provider]
    extra: ClassVar[str] = ""
    default_model: ClassVar[str] = ""
    model_env: ClassVar[tuple[str, ...]] = ()
    default_max_tokens: ClassVar[int | None] = None
    default_max_retries: ClassVar[int] = 2

    def __init__(self, model: str | None = None) -> None:
        """Initialise an empty conversation.

        Args:
            model: Model name. ``None``/blank falls back to ``model_env`` then ``default_model``.
        """
        from pyllmrouter._util import getenv_first

        self.model: str = (model or "").strip() or getenv_first(*self.model_env) or self.default_model
        self.conversation_history: list[Message] = []
        self.max_retries: int = self.default_max_retries
        self.retry_backoff: float = 0.5
        self._turn_lock = threading.Lock()
        self._turn_owner: int | None = None
        self._history_lock = threading.RLock()

    # ------------------------------------------------------------------ contract
    @classmethod
    @abstractmethod
    def check_available(cls) -> ProviderStatus:
        """Probe availability cheaply, without spending tokens or mutating state.

        Returns:
            A :class:`ProviderStatus` explaining whether the backend is usable.
        """

    @abstractmethod
    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Yield response text chunks for ``messages`` (system message first, if any).

        Implementations must be re-entrant (no per-call state on ``self``), must not touch
        ``conversation_history``, and may raise any exception: :meth:`chat_stream` normalises it
        to :class:`LLMError`. Raise :class:`TransientLLMError` for retryable failures.

        Args:
            messages: Full message list to send.
            temperature: Sampling temperature, or ``None`` for the backend default.
            max_tokens: Output token cap, or ``None`` for the backend default.
        """

    # ------------------------------------------------------------------ turn lock
    def _acquire_turn(self) -> None:
        """Wait for exclusive use of the conversation.

        Raises:
            ChatBusyError: If the calling thread already holds the turn (re-entry).
        """
        me = threading.get_ident()
        if self._turn_owner == me:
            raise ChatBusyError(
                f"{self.provider.value}: this thread already has an open turn on this chat; "
                "finish or close that stream first"
            )
        self._turn_lock.acquire()
        self._turn_owner = me

    def _release_turn(self) -> None:
        """Give up exclusive use of the conversation."""
        self._turn_owner = None
        self._turn_lock.release()

    # ------------------------------------------------------------------ public API
    def chat_stream(
        self, user_message: str, temperature: float | None = 0.7, max_tokens: int | None = None
    ) -> Generator[str, None, None]:
        """Send a message and stream the reply.

        Turns on one chat are serialised. The exchange is committed to the history only if the
        stream completes. If the backend fails, the reply is empty, or the consumer stops early
        (``break``/``close()``/garbage collection), the user message is rolled back so the
        history never holds a dangling turn.

        Args:
            user_message: The user's message (non-empty text).
            temperature: Sampling temperature. Ignored (with a debug log) by backends without the knob.
            max_tokens: Maximum tokens in the reply; ``None`` uses the backend default.

        Returns:
            A generator of successive text chunks of the reply.

        Errors (all :class:`LLMError`): ``InvalidRequestError`` for a bad argument, ``ChatBusyError`` on
        same-thread re-entry (another stream of this thread is still open), and any backend failure
        or empty reply.
        """
        return self._turn(user_message, temperature, max_tokens, None)

    def _turn(
        self,
        user_message: str,
        temperature: float | None,
        max_tokens: int | None,
        cancelled: threading.Event | None,
    ) -> Generator[str, None, None]:
        """Run one turn (the generator behind :meth:`chat_stream` and :meth:`achat_stream`).

        Args:
            user_message: The user's message.
            temperature: Sampling temperature.
            max_tokens: Output cap.
            cancelled: Set by the async bridge when the consumer went away; checked once the
                turn lock is acquired so a cancelled, queued turn never reaches the backend.

        Yields:
            Successive text chunks of the reply.
        """
        self._validate(user_message, temperature, max_tokens)
        self._acquire_turn()
        entry: Message = {"role": "user", "content": user_message}
        chunks: list[str] = []
        committed = False
        try:
            if cancelled is not None and cancelled.is_set():
                return
            with self._history_lock:
                self.conversation_history.append(entry)
                snapshot = list(self.conversation_history)
            limit = max_tokens if max_tokens is not None else self.default_max_tokens
            try:
                yield from self._stream_with_retries(snapshot, temperature, limit, chunks)
            except LLMError:
                raise
            except Exception as exc:
                raise LLMError(f"{self.provider.value} request failed: {exc}") from exc
            reply = "".join(chunks)
            if not reply.strip():
                raise LLMError(f"{self.provider.value} returned an empty response")
            with self._history_lock:
                self.conversation_history.append({"role": "assistant", "content": reply})
            committed = True
        finally:
            if not committed:
                self._rollback(entry)
            self._release_turn()

    def _stream_with_retries(
        self, snapshot: list[Message], temperature: float | None, limit: int | None, chunks: list[str]
    ) -> Generator[str, None, None]:
        """Run ``_stream``, retrying transient failures that happen before any output.

        Args:
            snapshot: Message list to send.
            temperature: Sampling temperature.
            limit: Output token cap.
            chunks: Collector the produced chunks are appended to.

        Yields:
            Non-empty chunks.
        """
        attempt = 0
        while True:
            try:
                for chunk in self._stream(snapshot, temperature, limit):
                    if chunk:
                        chunks.append(chunk)
                        yield chunk
                return
            except TransientLLMError as exc:
                if chunks or attempt >= self.max_retries:
                    raise
                delay = self.retry_backoff * (2**attempt) + random.uniform(0, self.retry_backoff / 2)  # ruff: ignore[suspicious-non-cryptographic-random-usage]
                attempt += 1
                logger.warning(
                    "%s: transient failure (%s); retry %d/%d in %.2fs",
                    self.provider.value,
                    exc,
                    attempt,
                    self.max_retries,
                    delay,
                )
                _sleep(delay)

    def _rollback(self, entry: Message) -> None:
        """Remove ``entry`` (the dangling user message) from the history, by identity.

        Args:
            entry: The exact message dict that was appended for the failed turn.
        """
        with self._history_lock:
            for index in range(len(self.conversation_history) - 1, -1, -1):
                if self.conversation_history[index] is entry:
                    del self.conversation_history[index]
                    return

    @staticmethod
    def _validate(user_message: object, temperature: object, max_tokens: object) -> None:
        """Reject invalid call arguments before any state is touched.

        Args:
            user_message: Candidate message.
            temperature: Candidate temperature.
            max_tokens: Candidate token cap.

        Raises:
            InvalidRequestError: For an invalid argument.
        """
        if not isinstance(user_message, str) or not user_message.strip():
            raise InvalidRequestError("user_message must be a non-empty string")
        if temperature is not None and (
            isinstance(temperature, bool) or not isinstance(temperature, int | float) or not math.isfinite(temperature)
        ):
            raise InvalidRequestError("temperature must be a finite number or None")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
        ):
            raise InvalidRequestError("max_tokens must be a positive integer or None")

    def chat(self, user_message: str, temperature: float | None = 0.7, max_tokens: int | None = None) -> str:
        """Send a message and return the complete reply (blocking).

        Args:
            user_message: The user's message.
            temperature: Sampling temperature (see :meth:`chat_stream`).
            max_tokens: Maximum tokens in the reply; ``None`` uses the backend default.

        Returns:
            The full reply text.
        """
        return "".join(self.chat_stream(user_message, temperature, max_tokens))

    async def achat_stream(
        self, user_message: str, temperature: float | None = 0.7, max_tokens: int | None = None
    ) -> AsyncGenerator[str, None]:
        """Async variant of :meth:`chat_stream`; never blocks the event loop.

        The turn runs on a dedicated thread. Cancelling the task or leaving the
        ``async for`` early stops the worker, rolls the turn back and releases the lock
        (before the cancellation completes, so a following call on this chat is safe).
        Concurrent calls on the same chat are serialised.

        Args:
            user_message: The user's message.
            temperature: Sampling temperature (see :meth:`chat_stream`).
            max_tokens: Maximum tokens in the reply; ``None`` uses the backend default.

        Yields:
            Successive text chunks of the reply.
        """
        async for chunk in aiterate_sync(lambda stop: self._turn(user_message, temperature, max_tokens, stop)):
            yield chunk

    async def achat(self, user_message: str, temperature: float | None = 0.7, max_tokens: int | None = None) -> str:
        """Async variant of :meth:`chat`.

        Args:
            user_message: The user's message.
            temperature: Sampling temperature (see :meth:`chat_stream`).
            max_tokens: Maximum tokens in the reply; ``None`` uses the backend default.

        Returns:
            The full reply text.
        """
        return "".join([chunk async for chunk in self.achat_stream(user_message, temperature, max_tokens)])

    def verify_connection(self) -> bool:
        """Check that the backend answers a minimal live request (spends a few tokens).

        Does not touch the conversation. Retries transient failures like a normal turn.

        Returns:
            True on success; False (and a debug log) on any failure.
        """
        ping: list[Message] = [{"role": "user", "content": "Reply with the single word: ok"}]
        try:
            return any(self._stream_with_retries(ping, None, 16, []))
        except Exception:
            logger.debug("verify_connection failed for %s", self.provider.value, exc_info=True)
            return False

    def _verify_connection(self) -> bool:
        """Backward-compatible alias of :meth:`verify_connection`.

        Returns:
            Same as :meth:`verify_connection`.
        """
        return self.verify_connection()

    # ------------------------------------------------------------------ history
    def reset_conversation(self) -> None:
        """Clear the conversation history, including the system message.

        Waits for a running turn from another thread; raises ``ChatBusyError`` if the calling
        thread has an open stream on this chat.
        """
        self._acquire_turn()
        try:
            with self._history_lock:
                self.conversation_history = []
        finally:
            self._release_turn()

    def get_history(self) -> list[Message]:
        """Return a copy of the conversation history (never blocks, always consistent).

        Returns:
            Shallow copy of the message list.
        """
        with self._history_lock:
            return self.conversation_history.copy()

    def set_system_message(self, system_message: str) -> None:
        """Set or replace the system prompt (kept as the first history entry).

        Waits for a running turn from another thread.

        Args:
            system_message: System prompt guiding the model's behaviour.

        Raises ``ChatBusyError`` if the calling thread has an open stream on this chat.
        """
        self._acquire_turn()
        try:
            with self._history_lock:
                if self.conversation_history and self.conversation_history[0]["role"] == "system":
                    self.conversation_history.pop(0)
                self.conversation_history.insert(0, {"role": "system", "content": system_message})
        finally:
            self._release_turn()

    def __repr__(self) -> str:
        """Return an unambiguous representation (never includes credentials)."""
        return f"{type(self).__name__}(model={self.model!r}, turns={len(self.conversation_history)})"
