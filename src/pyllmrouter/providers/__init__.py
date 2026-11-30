"""Concrete chat backends (imported lazily by :mod:`pyllmrouter.registry`)."""

from pyllmrouter.providers.anthropic_api import AnthropicChat
from pyllmrouter.providers.antigravity_cli import AntigravityChat
from pyllmrouter.providers.claude_agent import ClaudeAgentLoginChat, ClaudeAgentTokenChat
from pyllmrouter.providers.codex import CodexChat
from pyllmrouter.providers.embedders import GeminiEmbedder, LlamaCppEmbedder, OllamaEmbedder
from pyllmrouter.providers.gemini_api import GeminiChat
from pyllmrouter.providers.llamacpp import LlamaCppChat, LlamaCppServer
from pyllmrouter.providers.ollama import OllamaChat

__all__ = [
    "AnthropicChat",
    "AntigravityChat",
    "ClaudeAgentLoginChat",
    "ClaudeAgentTokenChat",
    "CodexChat",
    "GeminiChat",
    "GeminiEmbedder",
    "LlamaCppChat",
    "LlamaCppEmbedder",
    "LlamaCppServer",
    "OllamaChat",
    "OllamaEmbedder",
]
