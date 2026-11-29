"""Keep the machine-readable documentation in sync with the code."""

from __future__ import annotations

import json
from pathlib import Path

from llmrouter import describe

ROOT = Path(__file__).resolve().parent.parent


def test_providers_json_matches_describe():
    committed = json.loads((ROOT / "docs" / "providers.json").read_text(encoding="utf-8"))
    assert committed == describe(), "run: uv run llmrouter describe > docs/providers.json"


def test_llm_docs_mention_every_provider():
    for provider in describe()["providers"]:
        for doc in ("README.md", "llms.txt", "llms-full.txt"):
            assert provider["id"] in (ROOT / doc).read_text(encoding="utf-8"), f"{doc} misses {provider['id']}"
