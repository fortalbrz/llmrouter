"""Tests for provider naming, probing, auto-detection precedence and the factory."""

from __future__ import annotations

import json
import logging

import pytest

from pyllmrouter import registry
from pyllmrouter.base import Provider, ProviderStatus
from pyllmrouter.errors import LLMError, NoProviderAvailableError, UnknownProviderError
from pyllmrouter.providers import (
    AnthropicChat,
    AntigravityChat,
    ClaudeAgentLoginChat,
    ClaudeAgentTokenChat,
    CodexChat,
    GeminiChat,
    LlamaCppChat,
    OllamaChat,
)
from tests.conftest import FakeChat

ORDER = [
    "claude-agent-token",
    "claude-agent-login",
    "anthropic",
    "gemini",
    "antigravity",
    "codex",
    "ollama",
    "llamacpp",
]


def _only_available(monkeypatch, available: set[Provider]) -> list[Provider]:
    """Make probe_provider report exactly ``available``; return the probe call log."""
    calls: list[Provider] = []

    def fake_probe(provider):
        provider = registry.normalize_provider(provider)
        calls.append(provider)
        return ProviderStatus(provider, provider in available, "stub")

    monkeypatch.setattr(registry, "probe_provider", fake_probe)
    return calls


class TestNames:
    def test_priority_order_is_the_documented_one(self):
        assert registry.provider_names() == ORDER
        assert [p.value for p in registry.PROVIDER_ORDER] == ORDER

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("claude", Provider.ANTHROPIC),  # backward compatible with the old --provider claude
            ("CLAUDE_API", Provider.ANTHROPIC),
            ("claude-oauth", Provider.CLAUDE_AGENT_TOKEN),
            ("claude-agent", Provider.CLAUDE_AGENT_LOGIN),
            ("google-genai", Provider.GEMINI),
            ("Antigravity_CLI", Provider.ANTIGRAVITY),
            ("agy", Provider.ANTIGRAVITY),
            ("openai-codex", Provider.CODEX),
            ("Codex_SDK", Provider.CODEX),
            ("ollama", Provider.OLLAMA),
            ("llama.cpp", Provider.LLAMACPP),
            ("llama-server", Provider.LLAMACPP),
            (" antigravity cli ", Provider.ANTIGRAVITY),
        ],
    )
    def test_normalize_aliases(self, raw, expected):
        assert registry.normalize_provider(raw) is expected

    def test_normalize_enum_passthrough(self):
        assert registry.normalize_provider(Provider.OLLAMA) is Provider.OLLAMA

    def test_unknown_provider_lists_valid_names(self):
        with pytest.raises(UnknownProviderError, match="claude-agent-token") as info:
            registry.normalize_provider("openai")
        assert isinstance(info.value, ValueError)
        assert isinstance(info.value, LLMError)

    def test_codex_sits_before_ollama_and_after_antigravity(self):
        order = registry.provider_names()
        assert order.index("antigravity") + 1 == order.index("codex")
        assert order.index("codex") + 1 == order.index("ollama")

    def test_legacy_gemini_cli_alias_maps_to_antigravity_with_a_warning(self, caplog):
        with caplog.at_level("WARNING", logger="pyllmrouter.registry"):
            assert registry.normalize_provider("gemini-cli") is Provider.ANTIGRAVITY
            assert registry.normalize_provider("Gemini_CLI") is Provider.ANTIGRAVITY
        assert "deprecated" in caplog.text
        caplog.clear()
        registry.normalize_provider("agy")
        assert not caplog.text  # only the legacy spelling warns

    def test_every_provider_has_a_class(self):
        classes = {p: registry.get_chat_class(p) for p in registry.PROVIDER_ORDER}
        assert classes == {
            Provider.CLAUDE_AGENT_TOKEN: ClaudeAgentTokenChat,
            Provider.CLAUDE_AGENT_LOGIN: ClaudeAgentLoginChat,
            Provider.ANTHROPIC: AnthropicChat,
            Provider.GEMINI: GeminiChat,
            Provider.ANTIGRAVITY: AntigravityChat,
            Provider.CODEX: CodexChat,
            Provider.OLLAMA: OllamaChat,
            Provider.LLAMACPP: LlamaCppChat,
        }
        for provider, cls in classes.items():
            assert cls.provider is provider


class TestProbing:
    def test_probe_provider_never_raises(self, monkeypatch):
        class Crashing:
            @staticmethod
            def check_available():
                raise RuntimeError("probe bug")

        monkeypatch.setattr(registry, "get_chat_class", lambda _p: Crashing)
        status = registry.probe_provider("ollama")
        assert status.available is False
        assert "probe bug" in status.detail

    def test_probe_providers_covers_all_in_order(self, monkeypatch):
        _only_available(monkeypatch, set())
        statuses = registry.probe_providers()
        assert [s.provider.value for s in statuses] == ORDER

    def test_probe_providers_subset(self, monkeypatch):
        _only_available(monkeypatch, {Provider.OLLAMA})
        statuses = registry.probe_providers(["ollama", "claude"])
        assert [(s.provider, s.available) for s in statuses] == [
            (Provider.OLLAMA, True),
            (Provider.ANTHROPIC, False),
        ]


class TestDetection:
    def test_first_available_in_priority_order_wins(self, monkeypatch):
        calls = _only_available(monkeypatch, {Provider.GEMINI, Provider.OLLAMA, Provider.LLAMACPP})
        assert registry.detect_provider() is Provider.GEMINI
        assert calls == [
            Provider.CLAUDE_AGENT_TOKEN,
            Provider.CLAUDE_AGENT_LOGIN,
            Provider.ANTHROPIC,
            Provider.GEMINI,
        ]  # stops at the first hit

    @pytest.mark.parametrize("winner", list(registry.PROVIDER_ORDER))
    def test_each_provider_can_win(self, monkeypatch, winner):
        _only_available(monkeypatch, {winner})
        assert registry.detect_provider() is winner

    def test_custom_order(self, monkeypatch):
        _only_available(monkeypatch, {Provider.OLLAMA, Provider.ANTHROPIC})
        assert registry.detect_provider(["ollama", "anthropic"]) is Provider.OLLAMA

    def test_none_available_reports_every_reason(self, monkeypatch):
        _only_available(monkeypatch, set())
        with pytest.raises(NoProviderAvailableError) as info:
            registry.detect_provider()
        assert len(info.value.statuses) == 8
        message = str(info.value)
        for name in ORDER:
            assert name in message

    def test_detection_is_logged(self, monkeypatch, caplog):
        _only_available(monkeypatch, {Provider.OLLAMA})
        with caplog.at_level(logging.INFO, logger="pyllmrouter.registry"):
            registry.detect_provider()
        assert "auto-detected provider ollama" in caplog.text

    def test_real_probes_oauth_token_beats_api_key(self, monkeypatch):
        """End-to-end precedence with the real probes (no stubs): token > API key > Gemini key."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        monkeypatch.setattr("pyllmrouter.providers.claude_agent.claude_login_status", lambda: (False, "no login"))
        assert registry.detect_provider() is Provider.ANTHROPIC
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
        assert registry.detect_provider() is Provider.CLAUDE_AGENT_TOKEN

    def test_real_probes_login_beats_api_key(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        monkeypatch.setattr("pyllmrouter.providers.claude_agent.claude_login_status", lambda: (True, "logged in"))
        assert registry.detect_provider() is Provider.CLAUDE_AGENT_LOGIN


class TestResolveProvider:
    def test_explicit_provider_skips_detection(self, monkeypatch):
        calls = _only_available(monkeypatch, {Provider.GEMINI})
        assert registry.resolve_provider("ollama") is Provider.OLLAMA
        assert calls == []

    def test_env_variable_skips_detection(self, monkeypatch):
        calls = _only_available(monkeypatch, {Provider.GEMINI})
        monkeypatch.setenv("pyllmrouter_PROVIDER", "llamacpp")
        assert registry.resolve_provider() is Provider.LLAMACPP
        assert calls == []

    def test_explicit_beats_env(self, monkeypatch):
        monkeypatch.setenv("pyllmrouter_PROVIDER", "llamacpp")
        assert registry.resolve_provider("gemini") is Provider.GEMINI

    @pytest.mark.parametrize("unset", [None, "", "  ", "auto", "AUTO"])
    def test_unset_values_trigger_detection(self, monkeypatch, unset):
        _only_available(monkeypatch, {Provider.OLLAMA})
        assert registry.resolve_provider(unset) is Provider.OLLAMA

    def test_auto_in_env_triggers_detection(self, monkeypatch):
        _only_available(monkeypatch, {Provider.GEMINI})
        monkeypatch.setenv("pyllmrouter_PROVIDER", "auto")
        assert registry.resolve_provider() is Provider.GEMINI

    def test_unknown_explicit_provider_is_an_error_not_a_fallback(self, monkeypatch):
        _only_available(monkeypatch, {Provider.OLLAMA})
        with pytest.raises(UnknownProviderError):
            registry.resolve_provider("nope")


class TestCreateChat:
    def test_explicit_provider_and_model(self):
        chat = registry.create_chat("ollama", "qwen3:8b")
        assert isinstance(chat, OllamaChat)
        assert chat.model == "qwen3:8b"

    def test_kwargs_are_forwarded(self):
        chat = registry.create_chat("ollama", base_url="http://box:1234/")
        assert isinstance(chat, OllamaChat)
        assert chat.base_url == "http://box:1234"

    def test_bad_kwargs_become_llm_error(self):
        with pytest.raises(LLMError, match="Invalid options for provider ollama"):
            registry.create_chat("ollama", nonsense=1)

    def test_models_mapping_applies_to_the_detected_provider(self, monkeypatch):
        _only_available(monkeypatch, {Provider.OLLAMA})
        chat = registry.create_chat(models={"anthropic": "claude-x", Provider.OLLAMA: "qwen3:4b"})
        assert isinstance(chat, OllamaChat)
        assert chat.model == "qwen3:4b"

    def test_models_mapping_beats_model_argument(self):
        chat = registry.create_chat("ollama", "ignored", models={"ollama": "wins"})
        assert chat.model == "wins"

    def test_model_argument_used_when_mapping_has_no_entry(self):
        chat = registry.create_chat("ollama", "fallback-model", models={"gemini": "g"})
        assert chat.model == "fallback-model"

    def test_default_models_apply_only_when_nothing_else_names_a_model(self, monkeypatch):
        defaults = {"ollama": "app-default", Provider.ANTHROPIC: "claude-app"}
        assert registry.create_chat("ollama", default_models=defaults).model == "app-default"
        assert registry.create_chat("ollama", "explicit", default_models=defaults).model == "explicit"
        assert registry.create_chat("ollama", models={"ollama": "mapped"}, default_models=defaults).model == "mapped"
        monkeypatch.setenv("OLLAMA_MODEL", "from-env")
        assert registry.create_chat("ollama", default_models=defaults).model == "from-env"  # env beats app default
        assert registry.create_chat("ollama", "  ", default_models=defaults).model == "from-env"

    def test_plain_provider_keyed_dicts_are_accepted(self):
        """A dict[Provider, str] must type-check and work (Mapping keys are invariant)."""
        by_enum: dict[Provider, str] = {Provider.OLLAMA: "enum-keyed"}
        assert registry.create_chat("ollama", default_models=by_enum).model == "enum-keyed"
        assert registry.create_chat("ollama", models=by_enum).model == "enum-keyed"

    def test_default_models_for_other_providers_are_ignored(self):
        assert registry.create_chat("ollama", default_models={"gemini": "g"}).model == "qwen3:8b"

    def test_auto_detection_when_nothing_is_set(self, monkeypatch):
        _only_available(monkeypatch, {Provider.OLLAMA})
        assert isinstance(registry.create_chat(), OllamaChat)

    def test_no_provider_error_propagates(self, monkeypatch):
        _only_available(monkeypatch, set())
        with pytest.raises(NoProviderAvailableError):
            registry.create_chat()

    def test_complete_one_shot(self, monkeypatch):
        seen = {}

        def fake_create(provider, model, **kwargs):
            seen.update(provider=provider, model=model, kwargs=kwargs)
            return FakeChat()

        monkeypatch.setattr(registry, "create_chat", fake_create)
        reply = registry.complete("hi", system="be brief", provider="ollama", model="m", base_url="u")
        assert reply == "hello world"
        assert seen == {"provider": "ollama", "model": "m", "kwargs": {"base_url": "u"}}

    def test_complete_without_system(self, monkeypatch):
        chat = FakeChat()
        monkeypatch.setattr(registry, "create_chat", lambda *_a, **_k: chat)
        registry.complete("hi")
        assert chat.calls[0][0] == [{"role": "user", "content": "hi"}]


class TestDescribe:
    def test_describe_is_json_serialisable_and_complete(self):
        data = registry.describe()
        json.dumps(data)
        assert data["selection"]["order"] == ORDER
        assert [p["id"] for p in data["providers"]] == ORDER
        assert [p["priority"] for p in data["providers"]] == list(range(1, 9))
        assert data["providers"][0]["install"] == "pip install 'pyllmrouter[claude-agent]'"
        assert data["providers"][4]["install"] == "pip install pyllmrouter"  # antigravity needs no extra
        assert data["providers"][5]["install"] == "pip install 'pyllmrouter[codex]'"
