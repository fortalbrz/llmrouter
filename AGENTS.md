# AGENTS.md

Guidelines for any agent (human or AI) contributing to **pyllmrouter**. Machine-readable overview: [`llms.txt`](llms.txt),
[`llms-full.txt`](llms-full.txt). User docs: [`README.md`](README.md).

## What this is

One thread-safe, async-capable chat API over eight LLM backends with deterministic auto-detection. The core stays tiny
(`httpx` only); every provider SDK is an optional extra imported **lazily inside the provider**.

## Hard rules

- **Selection**: auto-detection runs *only* when no provider is set. An explicit provider is never probed and never
  silently replaced. Priority order lives in `registry.SPECS` and must match `base.Provider` declaration order.
- **Errors**: everything raised derives from `LLMError`. Probes never raise. Empty replies are errors. Raise
  `TransientLLMError` (and only that) for failures that are safe to retry.
- **History**: a turn is committed only when the full reply arrived (see `BaseChat._turn`); failures, early close and
  cancellation roll back by identity.
- **Concurrency**: chat instances are shareable (per-instance turn lock, serialised turns); the lock is not re-entrant
  (`ChatBusyError`). Provider `_stream` implementations must be **re-entrant**: no per-call state on `self`, clients,
  temp dirs and subprocesses are created per call. No module-level mutable state. Never block the event loop: async
  goes through `bridge.aiterate_sync`.
- **Retries**: only before the first output chunk (never duplicate text); timeouts on every backend.
- **Credentials**: never log or `repr` a key/token (not even the masked output of a CLI). Subprocess launches use argv
  lists, never a shell, and neutralise conflicting credential variables (`blank_env`).
- **Anthropic**: never send `temperature` / `top_p` / `top_k` (current models and the SDK reject them).
- **Plain chat**: agentic backends (Agent SDK, `agy`, Codex) run with tools disabled / read-only / empty temp directory.

- **Embeddings**: same selection rules as chat but only over providers whose `ProviderSpec.embedder` is set; an incapable
  provider is a clear error, never a fallback. Embedders are stateless (no locks); validate the backend's answer; vectors of
  different models are never comparable (`BaseEmbedder.signature`).

## Adding a provider

1. `src/pyllmrouter/providers/<name>.py`: subclass `BaseChat`; set `provider`, `extra`, `default_model`, `model_env`;
   implement `check_available()` (cheap, no tokens) and `_stream()`. CLI backends use `_process.stream_process`.
2. Add a `Provider` member and a `ProviderSpec` in `registry.py` (priority = position); export it in `providers/__init__.py`.
3. Tests in `tests/` using fakes (no network) and, for CLIs, real child processes (`python -c`); regenerate the catalogue:
   `uv run pvpyllmrouter describe > docs/providers.json`.
4. If the backend has an embeddings API, add an `Embedder` in `providers/embedders.py` and set `ProviderSpec.embedder`.
5. Update the README tables, `llms.txt` and `llms-full.txt` (`tests/test_docs.py` fails if they drift).

## Quality gates (CI fix order)

`uv run ruff format .` → `uv run ruff check . --fix` → `uv run pyrefly check` → `uv run pytest` (coverage ≥ 90 %).

Package management: **`uv` only** (`uv add`, `uv sync --all-extras`); commit `uv.lock`; never bare `pip`.
Style is enforced by [`ruff.toml`](ruff.toml) (Google docstrings, absolute imports, lazy `%` logging) – do not restate it here.
