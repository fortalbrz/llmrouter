"""Tests for the ``pyllmrouter`` command line."""

from __future__ import annotations

import io
import json
import runpy
from typing import Any

import pytest

from pyllmrouter import cli
from pyllmrouter.base import Provider, ProviderStatus
from pyllmrouter.errors import LLMError, NoProviderAvailableError
from tests.conftest import FakeChat


@pytest.fixture
def fake_create(monkeypatch):
    holder: dict[str, Any] = {"chat": FakeChat(), "args": None}

    def create(provider, model):
        holder["args"] = (provider, model)
        return holder["chat"]

    monkeypatch.setattr(cli, "create_chat", create)
    return holder


def _statuses():
    return [
        ProviderStatus(Provider.ANTHROPIC, True, "key set"),
        ProviderStatus(Provider.OLLAMA, False, "down"),
    ]


class TestProvidersCommand:
    def test_text_table(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "probe_providers", _statuses)
        assert cli.main(["providers"]) == 0
        out = capsys.readouterr().out
        assert "1. [OK ] anthropic" in out
        assert "2. [-- ] ollama" in out

    def test_json(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "probe_providers", _statuses)
        assert cli.main(["providers", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)[0] == {
            "provider": "anthropic",
            "available": True,
            "detail": "key set",
        }


class TestDetectAndDescribe:
    def test_detect_prints_provider(self, monkeypatch, capsys):
        monkeypatch.setattr(cli, "detect_provider", lambda: Provider.OLLAMA)
        assert cli.main(["detect"]) == 0
        assert capsys.readouterr().out.strip() == "ollama"

    def test_detect_failure_exit_code(self, monkeypatch, capsys):
        def none():
            raise NoProviderAvailableError(_statuses())

        monkeypatch.setattr(cli, "detect_provider", none)
        assert cli.main(["detect"]) == 1
        assert "No LLM provider is available" in capsys.readouterr().err

    def test_describe_is_json(self, capsys):
        assert cli.main(["describe"]) == 0
        assert json.loads(capsys.readouterr().out)["name"] == "pyllmrouter"


class TestAsk:
    def test_streams_reply(self, fake_create, capsys):
        assert cli.main(["ask", "hi", "-p", "ollama", "-m", "qwen", "-s", "be brief"]) == 0
        assert capsys.readouterr().out == "hello world\n"
        assert fake_create["args"] == ("ollama", "qwen")
        assert fake_create["chat"].conversation_history[0] == {"role": "system", "content": "be brief"}

    def test_no_stream(self, fake_create, capsys):
        assert cli.main(["ask", "hi", "--no-stream", "-t", "0.1", "--max-tokens", "9"]) == 0
        assert capsys.readouterr().out == "hello world\n"
        _, temperature, max_tokens = fake_create["chat"].calls[0]
        assert (temperature, max_tokens) == (0.1, 9)

    def test_prompt_from_stdin(self, fake_create, monkeypatch, capsys):
        monkeypatch.setattr("sys.stdin", io.StringIO("from stdin"))
        assert cli.main(["ask"]) == 0
        assert fake_create["chat"].conversation_history[0]["content"] == "from stdin"
        capsys.readouterr()

    def test_empty_prompt_is_a_usage_error(self, fake_create, monkeypatch, capsys):
        monkeypatch.setattr("sys.stdin", io.StringIO("  \n"))
        assert cli.main(["ask"]) == 2
        assert "empty prompt" in capsys.readouterr().err

    def test_llm_error_exit_code(self, monkeypatch, capsys):
        def fail(*_a):
            raise LLMError("backend down")

        monkeypatch.setattr(cli, "create_chat", fail)
        assert cli.main(["ask", "hi"]) == 1
        assert "backend down" in capsys.readouterr().err

    def test_verbose_enables_debug_logging(self, fake_create, capsys):
        import logging

        package_logger = logging.getLogger("pyllmrouter")
        handlers, level = list(package_logger.handlers), package_logger.level
        try:
            assert cli.main(["-v", "ask", "hi"]) == 0
            assert package_logger.level == logging.DEBUG
            assert len(package_logger.handlers) == len(handlers) + 1
        finally:
            package_logger.handlers[:] = handlers
            package_logger.setLevel(level)
        capsys.readouterr()


def test_python_dash_m_entry_point(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["pyllmrouter", "describe"])
    with pytest.raises(SystemExit) as info:
        runpy.run_module("pyllmrouter", run_name="__main__")
    assert info.value.code == 0
    assert json.loads(capsys.readouterr().out)["name"] == "pyllmrouter"
