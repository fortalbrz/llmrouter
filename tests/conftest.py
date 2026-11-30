"""Shared fixtures: every test runs with a clean, credential-free environment."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, ClassVar

import pytest

from pyllmrouter import base
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_ENV_VARS = (
    "pyllmrouter_PROVIDER",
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
    "AGY_CLI_PATH",
    "AGY_CLI_TIMEOUT",
    "AGY_CLI_MODEL",
    "AGY_CLI_MODE",
    "LOCALAPPDATA",
    "CODEX_CLI_PATH",
    "CODEX_MODEL",
    "CODEX_HOME",
    "CODEX_TIMEOUT",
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
    """Remove every pyllmrouter-relevant variable and point HOME at an empty directory."""
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(base, "_sleep", lambda _s: None)  # retries must never really sleep in tests


class FakeChat(BaseChat):
    """Scriptable backend.

    ``script`` is the list of chunks to produce or an exception to raise. ``delay`` sleeps per chunk
    (to make concurrency observable). ``fail_first`` raises that exception on the first N attempts.
    Class-wide counters track how many streams were in flight at once.
    """

    provider: ClassVar[Provider] = Provider.OLLAMA
    default_model: ClassVar[str] = "fake-default"
    model_env: ClassVar[tuple[str, ...]] = ("FAKE_MODEL",)

    def __init__(
        self,
        model: str | None = None,
        script: list[str] | Exception | None = None,
        *,
        delay: float = 0.0,
        fail_first: tuple[int, Exception] | None = None,
    ) -> None:
        super().__init__(model)
        self.script: list[str] | Exception = ["hello", " world"] if script is None else script
        self.delay = delay
        self.fail_first = fail_first
        self.attempts = 0
        self.calls: list[tuple[list[Message], float | None, int | None]] = []
        self._counter_lock = threading.Lock()
        self.inflight = 0
        self.max_inflight = 0

    @classmethod
    def check_available(cls) -> ProviderStatus:
        return ProviderStatus(cls.provider, True, "fake")

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        with self._counter_lock:
            self.calls.append((messages, temperature, max_tokens))
            self.attempts += 1
            attempt = self.attempts
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            if self.fail_first and attempt <= self.fail_first[0]:
                raise self.fail_first[1]
            if isinstance(self.script, Exception):
                raise self.script
            for chunk in self.script:
                if self.delay:
                    time.sleep(self.delay)
                yield chunk
        finally:
            with self._counter_lock:
                self.inflight -= 1


@pytest.fixture
def fake_chat() -> FakeChat:
    return FakeChat()
