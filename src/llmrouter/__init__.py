"""llmrouter - one chat interface, seven LLM backends, automatic provider detection.

Quick start::

    from llmrouter import create_chat

    chat = create_chat()                      # auto-detect (priority order below)
    chat = create_chat("ollama", "qwen3:8b")  # or pick explicitly
    print(chat.chat("Say hi in one word"))

Priority order used by auto-detection (only when no provider is set):
``claude-agent-token`` > ``claude-agent-login`` > ``anthropic`` > ``gemini`` >
``gemini-cli`` > ``ollama`` > ``llamacpp``.
"""

from __future__ import annotations

from llmrouter._version import __version__
from llmrouter.base import BaseChat, Message, Provider, ProviderStatus
from llmrouter.errors import LLMError, NoProviderAvailableError, ProviderUnavailableError, UnknownProviderError
from llmrouter.providers import (
    AnthropicChat,
    ClaudeAgentLoginChat,
    ClaudeAgentTokenChat,
    GeminiChat,
    GeminiCliChat,
    LlamaCppChat,
    LlamaCppServer,
    OllamaChat,
)
from llmrouter.registry import (
    PROVIDER_ORDER,
    complete,
    create_chat,
    describe,
    detect_provider,
    get_chat_class,
    normalize_provider,
    probe_provider,
    probe_providers,
    provider_names,
    resolve_provider,
)

__all__ = [
    "PROVIDER_ORDER",
    "AnthropicChat",
    "BaseChat",
    "ClaudeAgentLoginChat",
    "ClaudeAgentTokenChat",
    "GeminiChat",
    "GeminiCliChat",
    "LLMError",
    "LlamaCppChat",
    "LlamaCppServer",
    "Message",
    "NoProviderAvailableError",
    "OllamaChat",
    "Provider",
    "ProviderStatus",
    "ProviderUnavailableError",
    "UnknownProviderError",
    "__version__",
    "complete",
    "create_chat",
    "describe",
    "detect_provider",
    "get_chat_class",
    "normalize_provider",
    "probe_provider",
    "probe_providers",
    "provider_names",
    "resolve_provider",
]
