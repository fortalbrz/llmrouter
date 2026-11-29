"""Shared fixtures: every test runs with a clean, credential-free environment."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import pytest

from llmrouter.base import BaseChat, Message, Provider, ProviderStatus

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_ENV_VARS = (
    "LLMROUTER_PROVIDER",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CLI_PATH",
    "CLAUDE_AGENT_MODEL",
    "CLAUDE_MODEL",
    "CLAUDE_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_MODEL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_CLI_PATH",
    "GEMINI_CLI_HOME",
    "GEMINI_CLI_TIMEOUT",
    "GEMINI_CLI_MODEL",
    "OLLAMA_SERVER",
    "OLLAMA_HOST",
    "OLLAMA_MODEL",
    "LLAMACPP_SERVER",
    "LLAMACPP_MODEL",
    "LLAMACPP_API_KEY",
    "LLAMACPP_CLI_PATH",
)


@pytest.fixture
def _clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Remove every llmrouter-relevant variable and point HOME at an empty directory."""
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


class FakeChat(BaseChat):
    """Scriptable backend: ``script`` is the list of chunks (or an exception) to produce."""

    provider: ClassVar[Provider] = Provider.OLLAMA
    default_model: ClassVar[str] = "fake-default"
    model_env: ClassVar[tuple[str, ...]] = ("FAKE_MODEL",)

    def __init__(self, model: str | None = None, script: list[str] | Exception | None = None) -> None:
        super().__init__(model)
        self.script: list[str] | Exception = ["hello", " world"] if script is None else script
        self.calls: list[tuple[list[Message], float | None, int | None]] = []

    @classmethod
    def check_available(cls) -> ProviderStatus:
        return ProviderStatus(cls.provider, True, "fake")

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        self.calls.append((messages, temperature, max_tokens))
        if isinstance(self.script, Exception):
            raise self.script
        yield from self.script


@pytest.fixture
def fake_chat() -> FakeChat:
    return FakeChat()
