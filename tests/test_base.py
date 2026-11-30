"""Tests for the BaseChat contract: history, streaming rollback, error normalisation."""

from __future__ import annotations

import asyncio

import pytest

from pyllmrouter.base import Provider, ProviderStatus, render_prompt, split_system
from pyllmrouter.errors import LLMError
from tests.conftest import FakeChat


class TestModelResolution:
    def test_explicit_model_wins(self, monkeypatch):
        monkeypatch.setenv("FAKE_MODEL", "from-env")
        assert FakeChat("explicit").model == "explicit"

    def test_env_model_used_when_blank(self, monkeypatch):
        monkeypatch.setenv("FAKE_MODEL", "from-env")
        assert FakeChat("  ").model == "from-env"

    def test_default_model(self):
        assert FakeChat().model == "fake-default"

    def test_model_is_stripped(self):
        assert FakeChat("  qwen3:8b \n").model == "qwen3:8b"


class TestChat:
    def test_chat_returns_joined_reply_and_commits_history(self, fake_chat):
        assert fake_chat.chat("hi") == "hello world"
        assert fake_chat.get_history() == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello world"},
        ]

    def test_chat_stream_yields_chunks(self, fake_chat):
        assert list(fake_chat.chat_stream("hi")) == ["hello", " world"]

    def test_empty_chunks_are_skipped(self):
        chat = FakeChat(script=["", "a", "", "b"])
        assert list(chat.chat_stream("x")) == ["a", "b"]

    def test_arguments_are_forwarded(self, fake_chat):
        fake_chat.chat("hi", temperature=0.2, max_tokens=50)
        _, temperature, max_tokens = fake_chat.calls[0]
        assert (temperature, max_tokens) == (0.2, 50)

    def test_default_max_tokens_comes_from_class(self, monkeypatch):
        monkeypatch.setattr(FakeChat, "default_max_tokens", 123)
        chat = FakeChat()
        chat.chat("hi")
        assert chat.calls[0][2] == 123

    def test_system_message_is_sent_first(self, fake_chat):
        fake_chat.set_system_message("be brief")
        fake_chat.chat("hi")
        sent = fake_chat.calls[0][0]
        assert sent[0] == {"role": "system", "content": "be brief"}
        assert sent[-1] == {"role": "user", "content": "hi"}

    def test_backend_exception_is_wrapped_and_history_rolled_back(self):
        chat = FakeChat(script=RuntimeError("boom"))
        with pytest.raises(LLMError, match="boom"):
            chat.chat("hi")
        assert chat.conversation_history == []

    def test_llm_error_is_not_double_wrapped(self):
        chat = FakeChat(script=LLMError("specific"))
        with pytest.raises(LLMError) as info:
            chat.chat("hi")
        assert str(info.value) == "specific"

    def test_empty_reply_raises_and_rolls_back(self):
        chat = FakeChat(script=["  ", ""])
        with pytest.raises(LLMError, match="empty response"):
            chat.chat("hi")
        assert chat.conversation_history == []

    def test_early_close_rolls_back_dangling_user_turn(self, fake_chat):
        stream = fake_chat.chat_stream("hi")
        assert next(stream) == "hello"
        stream.close()
        assert fake_chat.conversation_history == []

    def test_multi_turn_history_accumulates(self, fake_chat):
        fake_chat.chat("one")
        fake_chat.chat("two")
        assert [m["content"] for m in fake_chat.conversation_history] == ["one", "hello world", "two", "hello world"]

    def test_achat(self, fake_chat):
        assert asyncio.run(fake_chat.achat("hi")) == "hello world"


class TestHistory:
    def test_set_system_message_replaces(self, fake_chat):
        fake_chat.set_system_message("a")
        fake_chat.conversation_history.append({"role": "user", "content": "x"})
        fake_chat.set_system_message("b")
        assert fake_chat.conversation_history[0] == {"role": "system", "content": "b"}
        assert len(fake_chat.conversation_history) == 2

    def test_get_history_is_a_copy(self, fake_chat):
        fake_chat.chat("hi")
        history = fake_chat.get_history()
        history.append({"role": "user", "content": "extra"})
        assert len(fake_chat.conversation_history) == 2

    def test_reset_clears_everything(self, fake_chat):
        fake_chat.set_system_message("a")
        fake_chat.chat("hi")
        fake_chat.reset_conversation()
        assert fake_chat.conversation_history == []

    def test_repr_has_no_credentials(self, fake_chat):
        assert repr(fake_chat) == "FakeChat(model='fake-default', turns=0)"


class TestVerifyConnection:
    def test_true_when_stream_yields(self, fake_chat):
        assert fake_chat.verify_connection() is True
        assert fake_chat._verify_connection() is True
        assert fake_chat.conversation_history == []  # does not pollute the history

    def test_false_on_error(self):
        assert FakeChat(script=RuntimeError("down")).verify_connection() is False

    def test_false_on_empty_stream(self):
        assert FakeChat(script=[]).verify_connection() is False


class TestHelpers:
    def test_split_system(self):
        messages = [
            {"role": "system", "content": "s1"},
            {"role": "user", "content": "u"},
            {"role": "system", "content": "s2"},
        ]
        system, turns = split_system(messages)
        assert system == "s1\n\ns2"
        assert turns == [{"role": "user", "content": "u"}]

    def test_split_system_absent(self):
        assert split_system([{"role": "user", "content": "u"}]) == ("", [{"role": "user", "content": "u"}])

    def test_render_prompt_single_turn_is_verbatim(self):
        assert render_prompt([{"role": "user", "content": "just this"}]) == "just this"

    def test_render_prompt_multi_turn_is_a_tagged_transcript(self):
        prompt = render_prompt(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
            ]
        )
        assert prompt.startswith("<conversation>")
        assert "<user>\nq1\n</user>" in prompt
        assert "<assistant>\na1\n</assistant>" in prompt
        assert prompt.rstrip().endswith("last User message.")

    def test_provider_str_is_the_identifier(self):
        assert str(Provider.ANTIGRAVITY) == "antigravity"
        assert str(Provider.CODEX) == "codex"
        assert Provider("ollama") is Provider.OLLAMA

    def test_status_to_dict(self):
        status = ProviderStatus(Provider.OLLAMA, True, "ok")
        assert status.to_dict() == {"provider": "ollama", "available": True, "detail": "ok"}
