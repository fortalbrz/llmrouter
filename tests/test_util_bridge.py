"""Tests for internal helpers and the async-to-sync bridge."""

from __future__ import annotations

import asyncio
import sys

import pytest

from pyllmrouter import _util
from pyllmrouter.bridge import iterate_async
from pyllmrouter.errors import ProviderUnavailableError


class TestUtil:
    def test_getenv_first_skips_blank_and_unset(self, monkeypatch):
        monkeypatch.setenv("A_VAR", "   ")
        monkeypatch.setenv("C_VAR", " value ")
        assert _util.getenv_first("MISSING_VAR", "A_VAR", "C_VAR") == "value"

    def test_getenv_first_none(self):
        assert _util.getenv_first("MISSING_VAR") is None

    def test_module_available(self):
        assert _util.module_available("json") is True
        assert _util.module_available("definitely_not_a_module_xyz") is False
        assert _util.module_available("") is False

    def test_module_available_swallows_import_errors(self, monkeypatch):
        def boom(_name):
            raise ImportError

        monkeypatch.setattr(_util.importlib.util, "find_spec", boom)
        assert _util.module_available("anything") is False

    def test_require_module_raises_with_install_hint(self):
        with pytest.raises(ProviderUnavailableError, match=r"pyllmrouter\[ollama\]"):
            _util.require_module("definitely_not_a_module_xyz", "ollama")

    def test_require_module_passes_for_installed(self):
        _util.require_module("json", "none")

    def test_find_executable(self):
        assert _util.find_executable(None, " ", "definitely-not-a-binary", sys.executable) is not None
        assert _util.find_executable(None, "definitely-not-a-binary") is None

    def test_blank_env(self):
        assert _util.blank_env(("A", "B")) == {"A": "", "B": ""}


class TestIterateAsync:
    def test_yields_items_in_order(self):
        async def source():
            for i in range(3):
                yield i

        assert list(iterate_async(source)) == [0, 1, 2]

    def test_propagates_exceptions(self):
        async def source():
            yield 1
            raise ValueError("kaput")

        stream = iterate_async(source)
        assert next(stream) == 1
        with pytest.raises(ValueError, match="kaput"):
            next(stream)

    def test_early_close_stops_the_producer(self):
        finished = []

        async def source():
            try:
                for i in range(10_000):
                    yield i
                    await asyncio.sleep(0)
            finally:
                finished.append(True)

        stream = iterate_async(source)
        assert next(stream) == 0
        stream.close()  # type: ignore[attr-defined]
        assert finished == [True]

    def test_works_inside_a_running_event_loop(self):
        async def source():
            yield "x"

        async def caller():
            return list(iterate_async(source))

        assert asyncio.run(caller()) == ["x"]
