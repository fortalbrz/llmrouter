"""Provider-independent chat abstraction.

Every backend subclasses :class:`BaseChat` and implements only :meth:`BaseChat._stream`
and :meth:`BaseChat.check_available`. Conversation history, streaming bookkeeping,
error normalisation and the async wrapper live here, once.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, ClassVar

from llmrouter.errors import LLMError

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

logger = logging.getLogger(__name__)

Message = dict[str, str]
"""One chat message: ``{"role": "system" | "user" | "assistant", "content": str}``."""


class Provider(str, Enum):
    """Canonical provider identifiers, declared in auto-detection priority order."""

    CLAUDE_AGENT_TOKEN = "claude-agent-token"
    CLAUDE_AGENT_LOGIN = "claude-agent-login"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    GEMINI_CLI = "gemini-cli"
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
    """Stateful chat session over one LLM backend.

    A chat instance owns its conversation history and is **not** thread-safe: use one
    instance per thread/worker. Provider metadata (``provider``, ``extra``) is immutable
    class-level data and safe to share.

    Attributes:
        provider: Canonical provider identifier of this backend.
        extra: Name of the pip extra that installs the backend's SDK ("" if none).
        default_model: Model used when none is given and no environment override exists.
        model_env: Environment variables consulted (in order) for the model name.
        default_max_tokens: ``max_tokens`` used when the caller passes ``None`` (None = backend default).
        model: Effective model name ("" means "let the backend pick").
        conversation_history: Messages exchanged so far, system message first when set.
    """

    provider: ClassVar[Provider]
    extra: ClassVar[str] = ""
    default_model: ClassVar[str] = ""
    model_env: ClassVar[tuple[str, ...]] = ()
    default_max_tokens: ClassVar[int | None] = None

    def __init__(self, model: str | None = None) -> None:
        """Initialise an empty conversation.

        Args:
            model: Model name. ``None``/blank falls back to ``model_env`` then ``default_model``.
        """
        from llmrouter._util import getenv_first

        self.model: str = (model or "").strip() or getenv_first(*self.model_env) or self.default_model
        self.conversation_history: list[Message] = []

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

        Implementations raise any exception; :meth:`chat_stream` normalises it to
        :class:`LLMError`. They must not touch ``conversation_history``.

        Args:
            messages: Full message list to send.
            temperature: Sampling temperature, or ``None`` for the backend default.
            max_tokens: Output token cap, or ``None`` for the backend default.
        """

    # ------------------------------------------------------------------ public API
    def chat_stream(
        self, user_message: str, temperature: float | None = 0.7, max_tokens: int | None = None
    ) -> Generator[str, None, None]:
        """Send a message and stream the reply.

        The exchange is committed to the history only if the stream completes. If the
        backend fails, or the consumer stops early, the user message is rolled back so
        the history never holds a dangling turn.

        Args:
            user_message: The user's message.
            temperature: Sampling temperature. Ignored (with a debug log) by backends without the knob.
            max_tokens: Maximum tokens in the reply; ``None`` uses the backend default.

        Yields:
            Successive text chunks of the reply.

        Raises:
            LLMError: If the backend fails or returns an empty reply.
        """
        self.conversation_history.append({"role": "user", "content": user_message})
        chunks: list[str] = []
        completed = False
        try:
            limit = max_tokens if max_tokens is not None else self.default_max_tokens
            for chunk in self._stream(list(self.conversation_history), temperature, limit):
                if chunk:
                    chunks.append(chunk)
                    yield chunk
            completed = True
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"{self.provider.value} request failed: {exc}") from exc
        finally:
            if not completed:
                self.conversation_history.pop()
        reply = "".join(chunks)
        if not reply.strip():
            self.conversation_history.pop()
            raise LLMError(f"{self.provider.value} returned an empty response")
        self.conversation_history.append({"role": "assistant", "content": reply})

    def chat(self, user_message: str, temperature: float | None = 0.7, max_tokens: int | None = None) -> str:
        """Send a message and return the complete reply.

        Args:
            user_message: The user's message.
            temperature: Sampling temperature (see :meth:`chat_stream`).
            max_tokens: Maximum tokens in the reply; ``None`` uses the backend default.

        Returns:
            The full reply text.
        """
        return "".join(self.chat_stream(user_message, temperature, max_tokens))

    async def achat(self, user_message: str, temperature: float | None = 0.7, max_tokens: int | None = None) -> str:
        """Async variant of :meth:`chat` (runs the blocking call in a worker thread).

        Args:
            user_message: The user's message.
            temperature: Sampling temperature (see :meth:`chat_stream`).
            max_tokens: Maximum tokens in the reply; ``None`` uses the backend default.

        Returns:
            The full reply text.
        """
        return await asyncio.to_thread(self.chat, user_message, temperature, max_tokens)

    def verify_connection(self) -> bool:
        """Check that the backend answers a minimal live request (spends a few tokens).

        Returns:
            True on success; False (and a debug log) on any failure.
        """
        try:
            ping: list[Message] = [{"role": "user", "content": "Reply with the single word: ok"}]
            return any(chunk for chunk in self._stream(ping, None, 16))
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
        """Clear the conversation history, including the system message."""
        self.conversation_history = []

    def get_history(self) -> list[Message]:
        """Return a copy of the conversation history.

        Returns:
            Shallow copy of the message list.
        """
        return self.conversation_history.copy()

    def set_system_message(self, system_message: str) -> None:
        """Set or replace the system prompt (kept as the first history entry).

        Args:
            system_message: System prompt guiding the model's behaviour.
        """
        if self.conversation_history and self.conversation_history[0]["role"] == "system":
            self.conversation_history.pop(0)
        self.conversation_history.insert(0, {"role": "system", "content": system_message})

    def __repr__(self) -> str:
        """Return an unambiguous representation (never includes credentials)."""
        return f"{type(self).__name__}(model={self.model!r}, turns={len(self.conversation_history)})"
