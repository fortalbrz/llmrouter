"""Concrete chat backends (imported lazily by :mod:`llmrouter.registry`)."""

from llmrouter.providers.anthropic_api import AnthropicChat
from llmrouter.providers.claude_agent import ClaudeAgentLoginChat, ClaudeAgentTokenChat
from llmrouter.providers.gemini_api import GeminiChat
from llmrouter.providers.gemini_cli import GeminiCliChat
from llmrouter.providers.llamacpp import LlamaCppChat, LlamaCppServer
from llmrouter.providers.ollama import OllamaChat

__all__ = [
    "AnthropicChat",
    "ClaudeAgentLoginChat",
    "ClaudeAgentTokenChat",
    "GeminiChat",
    "GeminiCliChat",
    "LlamaCppChat",
    "LlamaCppServer",
    "OllamaChat",
]
