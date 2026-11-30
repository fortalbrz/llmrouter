"""Concrete chat backends (imported lazily by :mod:`llmrouter.registry`)."""

from llmrouter.providers.anthropic_api import AnthropicChat
from llmrouter.providers.antigravity_cli import AntigravityChat
from llmrouter.providers.claude_agent import ClaudeAgentLoginChat, ClaudeAgentTokenChat
from llmrouter.providers.codex import CodexChat
from llmrouter.providers.embedders import GeminiEmbedder, LlamaCppEmbedder, OllamaEmbedder
from llmrouter.providers.gemini_api import GeminiChat
from llmrouter.providers.llamacpp import LlamaCppChat, LlamaCppServer
from llmrouter.providers.ollama import OllamaChat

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
