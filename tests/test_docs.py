"""Keep the machine-readable documentation in sync with the code."""

from __future__ import annotations

import json
from pathlib import Path

from pyllmrouter import describe

ROOT = Path(__file__).resolve().parent.parent


def test_providers_json_matches_describe():
    committed = json.loads((ROOT / "docs" / "providers.json").read_text(encoding="utf-8"))
    assert committed == describe(), "run: uv run pyllmrouter describe > docs/providers.json"


def test_llm_docs_mention_every_provider():
    for provider in describe()["providers"]:
        for doc in ("README.md", "llms.txt", "llms-full.txt"):
            assert provider["id"] in (ROOT / doc).read_text(encoding="utf-8"), f"{doc} misses {provider['id']}"


def test_readme_embeds_the_oauth_screenshots_and_they_exist():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for image in ("img_claude_oath_001.png", "img_antigravity_oath_001.png"):
        assert f"docs/img/{image}" in readme, f"README does not embed {image}"
        assert (ROOT / "docs" / "img" / image).stat().st_size > 1000


def test_readme_documents_the_login_and_install_commands():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for command in (
        "claude setup-token",
        "irm https://antigravity.google/cli/install.ps1 | iex",
        "Invoke-RestMethod https://antigravity.google/cli/install.ps1 | Invoke-Expression",
        "curl -fsSL https://antigravity.google/cli/install.sh",
        "agy --version",
        "pip install google-antigravity",
        "npm install -g @openai/codex",
        "Sign in with ChatGPT",
        "codex login status",
    ):
        assert command in readme, f"README is missing: {command}"


def test_embeddings_are_documented_everywhere():
    for doc in ("README.md", "llms.txt", "llms-full.txt", "AGENTS.md"):
        assert "mbedding" in (ROOT / doc).read_text(encoding="utf-8"), doc
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for needle in ("create_embedder", "pyllmrouter_EMBEDDING_PROVIDER", "pyllmrouter embed", "signature"):
        assert needle in readme, needle


def test_no_stale_gemini_cli_provider_in_the_docs():
    for doc in ("llms.txt", "llms-full.txt", "docs/providers.json"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert "GEMINI_CLI" not in text, doc
    providers = describe()["providers"]
    assert "gemini-cli" not in [p["id"] for p in providers]  # only a deprecated alias of antigravity remains
    assert "gemini-cli" in next(p for p in providers if p["id"] == "antigravity")["aliases"]
