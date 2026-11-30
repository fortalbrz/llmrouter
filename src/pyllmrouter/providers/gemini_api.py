"""Gemini via the official ``google-genai`` SDK (``GEMINI_API_KEY``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyllmrouter._util import getenv_first, module_available, require_module
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus, split_system
from pyllmrouter.errors import LLMError, ProviderUnavailableError, TransientLLMError

if TYPE_CHECKING:
    from collections.abc import Iterator

KEY_ENV = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_TIMEOUT_MS = 600_000


class GeminiChat(BaseChat):
    """Gemini through the Google GenAI SDK (priority 4).

    Attributes:
        api_key: Key from ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``).
    """

    provider: ClassVar[Provider] = Provider.GEMINI
    extra: ClassVar[str] = "gemini"
    default_model: ClassVar[str] = "gemini-3.5-flash"
    model_env: ClassVar[tuple[str, ...]] = ("GEMINI_MODEL",)

    def __init__(self, model: str | None = None) -> None:
        """Create the chat, failing fast when no key is configured.

        Args:
            model: Gemini model id; blank uses ``GEMINI_MODEL`` then the default.

        Raises:
            ProviderUnavailableError: If no API key variable is set.
        """
        super().__init__(model)
        key = getenv_first(*KEY_ENV)
        if not key:
            raise ProviderUnavailableError("GEMINI_API_KEY environment variable is not set")
        self.api_key: str = key

    @classmethod
    def check_available(cls) -> ProviderStatus:
        """Probe: API key set and ``google-genai`` installed.

        Returns:
            The probe result.
        """
        if not getenv_first(*KEY_ENV):
            return ProviderStatus(cls.provider, False, "GEMINI_API_KEY is not set")
        if not module_available("google.genai"):
            return ProviderStatus(cls.provider, False, "google-genai not installed (pip install 'pyllmrouter[gemini]')")
        return ProviderStatus(cls.provider, True, "GEMINI_API_KEY is set")

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        """Stream the reply with ``models.generate_content_stream``.

        Args:
            messages: Full message list to send.
            temperature: Sampling temperature, or ``None`` for the model default.
            max_tokens: ``max_output_tokens``, or ``None`` for the model default.

        Yields:
            Text chunks.
        """
        require_module("google.genai", self.extra)
        from google import genai
        from google.genai import errors as genai_errors, types

        system, turns = split_system(messages)
        contents = [
            types.Content(role="model" if t["role"] == "assistant" else "user", parts=[types.Part(text=t["content"])])
            for t in turns
        ]
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        client = genai.Client(api_key=self.api_key, http_options=types.HttpOptions(timeout=_TIMEOUT_MS))
        try:
            for chunk in client.models.generate_content_stream(model=self.model, contents=contents, config=config):
                if chunk.text:
                    yield chunk.text
        except genai_errors.APIError as exc:
            error_type = TransientLLMError if exc.code in _RETRYABLE_STATUS else LLMError
            raise error_type(f"Gemini API error {exc.code}: {exc.message}") from exc
