"""Claude via the official Anthropic API (``ANTHROPIC_API_KEY``).

Uses the ``anthropic`` SDK with streaming. ``temperature`` is intentionally **not** sent:
current Claude models and API versions reject sampling parameters with a 400, and the
SDK no longer accepts them.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

from pyllmrouter._util import getenv_first, module_available, require_module
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus, split_system
from pyllmrouter.errors import LLMError, ProviderUnavailableError

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

KEY_ENV = ("ANTHROPIC_API_KEY", "CLAUDE_TOKEN")
# Models whose API supports the server-side refusal fallback (see Anthropic docs: refusals-and-fallback).
_FALLBACK_MODELS = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_TIMEOUT_S = 600.0


class AnthropicChat(BaseChat):
    """Claude through the Anthropic Messages API (priority 3).

    Attributes:
        api_key: Key from ``ANTHROPIC_API_KEY`` (or the legacy ``CLAUDE_TOKEN``).
        fallbacks: When True (default) and the model supports it, enable the server-side
            refusal fallback so a safety-classifier decline is retried transparently.
    """

    provider: ClassVar[Provider] = Provider.ANTHROPIC
    extra: ClassVar[str] = "anthropic"
    default_model: ClassVar[str] = "claude-opus-5-5"
    model_env: ClassVar[tuple[str, ...]] = ("CLAUDE_MODEL", "ANTHROPIC_MODEL")
    default_max_tokens: ClassVar[int | None] = 16000

    def __init__(self, model: str | None = None, *, fallbacks: bool = True) -> None:
        """Create the chat, failing fast when no key is configured.

        Args:
            model: Claude model id; blank uses ``CLAUDE_MODEL``/``ANTHROPIC_MODEL`` then the default.
            fallbacks: Enable the server-side refusal fallback where supported.

        Raises:
            ProviderUnavailableError: If no API key variable is set.
        """
        super().__init__(model)
        key = getenv_first(*KEY_ENV)
        if not key:
            raise ProviderUnavailableError("ANTHROPIC_API_KEY environment variable is not set")
        self.api_key: str = key
        self.fallbacks = fallbacks

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: API key set and ``anthropic`` installed.

        Returns:
            The probe result.
        """
        if not getenv_first(*KEY_ENV):
            return ProviderStatus(cls.provider, False, "ANTHROPIC_API_KEY is not set")
        if not module_available("anthropic"):
            return ProviderStatus(cls.provider, False, "anthropic not installed (pip install 'pyllmrouter[anthropic]')")
        return ProviderStatus(cls.provider, True, "ANTHROPIC_API_KEY is set")

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Stream the reply with ``client.messages.stream``.

        Args:
            messages: Full message list to send.
            temperature: Ignored (rejected by current Claude models).
            max_tokens: Output cap (the API requires one; default 16000).

        Yields:
            Text chunks.

        Raises:
            LLMError: On a ``refusal`` stop reason.
        """
        require_module("anthropic", self.extra)
        import anthropic

        if temperature is not None:
            logger.debug("anthropic provider does not send temperature")
        system, turns = split_system(messages)
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.default_max_tokens,
            "messages": turns,
        }
        if system:
            params["system"] = system

        client = anthropic.Anthropic(api_key=self.api_key, timeout=_TIMEOUT_S)
        if self.fallbacks and self.model in _FALLBACK_MODELS:
            manager = client.beta.messages.stream(betas=[_FALLBACK_BETA], fallbacks="default", **params)
        else:
            manager = client.messages.stream(**params)
        try:
            with manager as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Cannot reach the Anthropic API: {exc}") from exc
        if final.stop_reason == "refusal":
            raise LLMError("Claude declined the request (stop_reason=refusal)")
        if final.stop_reason == "max_tokens":
            logger.warning("Anthropic reply truncated at max_tokens=%s", params["max_tokens"])
