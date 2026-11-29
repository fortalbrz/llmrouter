# AGENTS.md

Guidelines for any agent (human or AI) contributing to **llmrouter**. Machine-readable overview: [`llms.txt`](llms.txt),
[`llms-full.txt`](llms-full.txt). User docs: [`README.md`](README.md).

## What this is

One chat API over seven LLM backends with deterministic auto-detection. The core stays tiny (`httpx` only); every
provider SDK is an optional extra imported **lazily inside the provider**.

## Hard rules

- **Selection**: auto-detection runs *only* when no provider is set. An explicit provider is never probed and never
  silently replaced. Priority order lives in `registry.SPECS` and must match `base.Provider` declaration order.
- **Errors**: everything raised derives from `LLMError`. Probes never raise. Empty replies are errors.
- **History**: a turn is committed only when the full reply arrived (see `BaseChat.chat_stream`).
- **Credentials**: never log or `repr` a key/token. Subprocess launches use argv lists, never a shell, and neutralise
  conflicting credential variables (`blank_env`).
- **Anthropic**: never send `temperature` / `top_p` / `top_k` (current models and the SDK reject them).
- **Thread safety**: class metadata is immutable; chat instances are single-owner. No module-level mutable state.

## Adding a provider

1. `src/llmrouter/providers/<name>.py`: subclass `BaseChat`; set `provider`, `extra`, `default_model`, `model_env`;
   implement `check_available()` (cheap, no tokens) and `_stream()`.
2. Add a `Provider` member and a `ProviderSpec` in `registry.py` (priority = position); export it in `providers/__init__.py`.
3. Tests in `tests/` using fakes (no network); regenerate the catalogue: `uv run llmrouter describe > docs/providers.json`.
4. Update the README tables, `llms.txt` and `llms-full.txt` (`tests/test_docs.py` fails if they drift).

## Quality gates (CI fix order)

`uv run ruff format .` → `uv run ruff check . --fix` → `uv run pyrefly check` → `uv run pytest` (coverage ≥ 90 %).

Package management: **`uv` only** (`uv add`, `uv sync --all-extras`); commit `uv.lock`; never bare `pip`.
Style is enforced by [`ruff.toml`](ruff.toml) (Google docstrings, absolute imports, lazy `%` logging) – do not restate it here.
