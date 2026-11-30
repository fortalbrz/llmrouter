"""llmrouter - one chat interface, eight LLM backends, automatic provider detection.

Quick start::

    from llmrouter import create_chat

    chat = create_chat()                      # auto-detect (priority order below)
    chat = create_chat("ollama", "qwen3:8b")  # or pick explicitly
    print(chat.chat("Say hi in one word"))

Priority order used by auto-detection (only when no provider is set):
``claude-agent-token`` > ``claude-agent-login`` > ``anthropic`` > ``gemini`` >
``antigravity`` > ``codex`` > ``ollama`` > ``llamacpp``.
"""

from __future__ import annotations

from llmrouter._version import __version__
from llmrouter.base import BaseChat, Message, Provider, ProviderStatus
from llmrouter.embeddings import BaseEmbedder, Vector
from llmrouter.errors import (
    ChatBusyError,
    InvalidRequestError,
    LLMError,
    NoProviderAvailableError,
    ProviderUnavailableError,
    TransientLLMError,
    UnknownProviderError,
)
from llmrouter.providers import (
    AnthropicChat,
    AntigravityChat,
    ClaudeAgentLoginChat,
    ClaudeAgentTokenChat,
    CodexChat,
    GeminiChat,
    GeminiEmbedder,
    LlamaCppChat,
    LlamaCppEmbedder,
    LlamaCppServer,
    OllamaChat,
    OllamaEmbedder,
)
from llmrouter.registry import (
    PROVIDER_ORDER,
    acomplete,
    acreate_chat,
    acreate_embedder,
    adetect_provider,
    aprobe_embedders,
    aprobe_providers,
    complete,
    create_chat,
    create_embedder,
    describe,
    detect_embedding_provider,
    detect_provider,
    embed,
    embedding_provider_names,
    get_chat_class,
    get_embedder_class,
    normalize_provider,
    probe_embedder,
    probe_embedders,
    probe_provider,
    probe_providers,
    provider_names,
    resolve_embedding_provider,
    resolve_provider,
)

__all__ = [
    "PROVIDER_ORDER",
    "AnthropicChat",
    "AntigravityChat",
    "BaseChat",
    "BaseEmbedder",
    "ChatBusyError",
    "ClaudeAgentLoginChat",
    "ClaudeAgentTokenChat",
    "CodexChat",
    "GeminiChat",
    "GeminiEmbedder",
    "InvalidRequestError",
    "LLMError",
    "LlamaCppChat",
    "LlamaCppEmbedder",
    "LlamaCppServer",
    "Message",
    "NoProviderAvailableError",
    "OllamaChat",
    "OllamaEmbedder",
    "Provider",
    "ProviderStatus",
    "ProviderUnavailableError",
    "TransientLLMError",
    "UnknownProviderError",
    "Vector",
    "__version__",
    "acomplete",
    "acreate_chat",
    "acreate_embedder",
    "adetect_provider",
    "aprobe_embedders",
    "aprobe_providers",
    "complete",
    "create_chat",
    "create_embedder",
    "describe",
    "detect_embedding_provider",
    "detect_provider",
    "embed",
    "embedding_provider_names",
    "get_chat_class",
    "get_embedder_class",
    "normalize_provider",
    "probe_provider",
    "probe_providers",
    "provider_names",
    "resolve_provider",
]
