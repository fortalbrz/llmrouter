# llmrouter

**One chat interface, seven LLM backends, automatic provider detection.**

`llmrouter` gives Python programs a single, small API (`create_chat()` → `chat()` / `chat_stream()`) on top of
Claude (Agent SDK or API), Gemini (API or CLI), Ollama and llama.cpp. If you do not choose a provider, it probes
all of them in a fixed priority order and uses the first one that works.

```python
from llmrouter import create_chat

chat = create_chat()  # no provider set → auto-detect
print(chat.chat("Name three primary colours."))
```

> Machine-readable docs for LLMs and agents: [`llms.txt`](llms.txt), [`llms-full.txt`](llms-full.txt),
> [`docs/providers.json`](docs/providers.json), [`AGENTS.md`](AGENTS.md), or run `llmrouter describe`.

---

## Contents

1. [Why](#why) · 2. [Install](#install) · 3. [Quick start](#quick-start) ·
4. [How a provider is chosen](#how-a-provider-is-chosen) · 5. [Provider guides](#provider-guides) ·
6. [Python API](#python-api) · 7. [Command line](#command-line) · 8. [Environment variables](#environment-variables) ·
9. [Recipes](#recipes) · 10. [Errors and resilience](#errors-and-resilience) · 11. [Troubleshooting](#troubleshooting) ·
12. [Using llmrouter in another project](#using-llmrouter-in-another-project) · 13. [Development](#development) ·
14. [Verification status](#verification-status)

---

## Why

* **One API.** The same `chat()` / `chat_stream()` / history calls work everywhere.
* **Bring whatever you have.** A Claude subscription token, a Claude login, an API key, a Gemini key, a Gemini
  account, a local Ollama or a llama.cpp server – whichever is available gets used.
* **Deterministic auto-detection**, only when you did not pick a provider (see [below](#how-a-provider-is-chosen)).
* **Tiny core.** The only hard dependency is `httpx`; every provider SDK is an optional extra, imported lazily.
* **Never mistakes an error for an answer.** Every failure is an `LLMError`; a failed turn never pollutes history.
* **LLM friendly.** `llms.txt`, `llms-full.txt`, `AGENTS.md`, JSON provider catalogue, and exhaustive docstrings.

## Install

`llmrouter` is installed from GitHub.

```bash
# everything (all provider SDKs)
uv add "llmrouter[all] @ git+https://github.com/fortalbrz/llmrouter.git"
# or with pip
pip install "llmrouter[all] @ git+https://github.com/fortalbrz/llmrouter.git"

# only what you use
pip install "llmrouter[ollama] @ git+https://github.com/fortalbrz/llmrouter.git"
```

| Extra | Installs | Needed by provider |
|---|---|---|
| `claude-agent` | `claude-agent-sdk` | `claude-agent-token`, `claude-agent-login` |
| `anthropic` | `anthropic` | `anthropic` |
| `gemini` | `google-genai` | `gemini` |
| `ollama` | `ollama` | `ollama` |
| *(none)* | – | `gemini-cli`, `llamacpp` (only need `httpx` / a binary) |
| `all` | all of the above | everything |

Requires Python ≥ 3.10.

## Quick start

```python
from llmrouter import create_chat

# 1. Automatic: first working provider in priority order.
chat = create_chat()

# 2. Explicit provider (and model).
chat = create_chat("ollama", "qwen3:8b")

# 3. Conversation with a system prompt.
chat.set_system_message("You answer in one sentence.")
print(chat.chat("What is a fugue?"))
print(chat.chat("And a canon?"))  # remembers the previous turn

# 4. Streaming.
for token in chat.chat_stream("Write a haiku about rain."):
    print(token, end="", flush=True)

# 5. One-shot helper (no chat object to keep around).
from llmrouter import complete

print(complete("Translate 'bom dia' to English", provider="claude"))
```

## How a provider is chosen

Provider selection has exactly two modes:

1. **A provider is set** – by the `provider` argument, `--provider`, or the `LLMROUTER_PROVIDER` environment
   variable (argument wins over variable). That provider is used. **No probing happens.** If it is unusable you get
   a precise error (missing credential, missing SDK, …). An unknown name is an error, never a silent fallback.
2. **No provider is set** (`None`, `""` or `"auto"`) – **auto-detection** walks all seven providers in this order and
   uses the first whose cheap probe succeeds:

| # | Provider id | Backend | "Available" means |
|---|---|---|---|
| 1 | `claude-agent-token` | Claude Agent SDK + `CLAUDE_CODE_OAUTH_TOKEN` | token variable set **and** `claude-agent-sdk` installed |
| 2 | `claude-agent-login` | Claude Agent SDK + interactive CLI login | SDK installed **and** `claude auth status` reports `loggedIn` |
| 3 | `anthropic` | Anthropic API (`ANTHROPIC_API_KEY`) | key set **and** `anthropic` installed |
| 4 | `gemini` | `google-genai` (`GEMINI_API_KEY`) | key set **and** `google-genai` installed |
| 5 | `gemini-cli` | Gemini CLI via `subprocess` (Google account OAuth) | `gemini` on `PATH` **and** `~/.gemini/oauth_creds.json` exists |
| 6 | `ollama` | Ollama server | `ollama` installed **and** `GET /api/tags` answers |
| 7 | `llamacpp` | llama.cpp `llama-server` | `GET /health` answers 200 |

Probes are cheap and side-effect free: **no tokens are spent**. If none works, `NoProviderAvailableError` lists the
reason for every provider. The choice is logged at `INFO` (logger `llmrouter.registry`).

```bash
llmrouter providers      # probe all seven and show why each is (un)available
llmrouter detect         # print the provider auto-detection would pick
```

Accepted spellings (case-insensitive, `_`/space ≡ `-`): the canonical ids above, plus aliases such as `claude`
(= `anthropic`, backward compatible), `claude-oauth`, `claude-login`, `claude-agent`, `google`, `google-genai`,
`gemini-oauth`, `llama.cpp`, `llama-server`. Full list: `llmrouter describe`.

> **Note on the default.** Because auto-detection prefers paid-for Claude credentials, a machine that has
> `ANTHROPIC_API_KEY` set will use it when you give no provider. To stay local, set `LLMROUTER_PROVIDER=ollama`.

## Provider guides

Every provider honours `model=` (or its own environment variable); a blank model means "provider default".

### 1. `claude-agent-token` – Claude Agent SDK with an OAuth token

Uses your Claude subscription through the official [Claude Agent SDK].

```bash
pip install "llmrouter[claude-agent] @ git+https://github.com/fortalbrz/llmrouter.git"
claude setup-token                      # one-off: creates a long-lived token
export CLAUDE_CODE_OAUTH_TOKEN=...      # PowerShell: $env:CLAUDE_CODE_OAUTH_TOKEN = "..."
llmrouter ask -p claude-agent-token "hello"
```

* Model: `CLAUDE_AGENT_MODEL` / `CLAUDE_MODEL` or `model=` (alias such as `sonnet`, or a full id). Blank = CLI default.
* The SDK is used as **plain chat**: all built-in tools are disabled, one turn, no project settings loaded.
* `temperature` and `max_tokens` are **not supported** by the Agent SDK and are ignored (debug-logged).
* `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` are blanked for the child process so they cannot override the token.

### 2. `claude-agent-login` – Claude Agent SDK with the interactive CLI login

Same engine, but authenticated by the stored `claude` CLI login.

```bash
claude auth login        # one-off, interactive (opens a browser)
llmrouter ask -p claude-agent-login "hello"
```

* Detection runs `claude auth status` with credential variables blanked, so an exported API key can never be
  mistaken for a login. If the CLI cannot be run, `~/.claude/.credentials.json` is used as evidence.
* `CLAUDE_CLI_PATH` points at a specific `claude` binary (the SDK's bundled binary is the last fallback).
* All other behaviour and limits are identical to tier 1.

### 3. `anthropic` – Claude API key

```bash
pip install "llmrouter[anthropic] @ git+https://github.com/fortalbrz/llmrouter.git"
export ANTHROPIC_API_KEY=sk-ant-...      # legacy name CLAUDE_TOKEN is also read
llmrouter ask -p anthropic "hello"
```

* Default model `claude-opus-5-5`; override with `model=`, `CLAUDE_MODEL` or `ANTHROPIC_MODEL`.
* Streams through the official SDK. `max_tokens` defaults to 16000 (the API requires one).
* **`temperature` is intentionally never sent**: current Claude models and API versions reject sampling
  parameters. It is accepted by the common API and ignored here.
* For models that support it, the server-side refusal fallback is enabled (`AnthropicChat(fallbacks=False)` opts
  out). A `refusal` stop reason raises `LLMError`; truncation at `max_tokens` is logged as a warning.

### 4. `gemini` – Gemini API key (`google-genai`)

```bash
pip install "llmrouter[gemini] @ git+https://github.com/fortalbrz/llmrouter.git"
export GEMINI_API_KEY=...                # GOOGLE_API_KEY also accepted
llmrouter ask -p gemini "hello"
```

* Default model `gemini-3.5-flash`; override with `model=` or `GEMINI_MODEL`.
* Supports `temperature` and `max_tokens` (`max_output_tokens`) and a real system instruction.

### 5. `gemini-cli` – Gemini CLI with a Google account (OAuth)

For local, personal automation: no API key, the Gemini CLI signed in with your Google account is driven through
`subprocess` in non-interactive (headless) mode.

```bash
npm install -g @google/gemini-cli
gemini                                    # one-off: sign in with Google in the browser
llmrouter ask -p gemini-cli "hello"
```

* The prompt is sent on **stdin** (`gemini -p "<instruction>"` appends it), so size and quoting are never an
  issue; no shell is involved. Output is streamed as it is printed.
* `GEMINI_CLI_PATH` selects the executable (use it if Google ships a successor binary); `GEMINI_CLI_TIMEOUT`
  (default 600 s) kills a hung process; `GEMINI_CLI_HOME` relocates `.gemini/oauth_creds.json`;
  `GEMINI_CLI_MODEL` / `model=` passes `-m`.
* `GEMINI_API_KEY`, `GOOGLE_API_KEY` and `GOOGLE_GENAI_USE_VERTEXAI` are removed from the child's environment so
  the OAuth login is what gets used.
* `temperature` and `max_tokens` are not exposed by the CLI and are ignored.

### 6. `ollama` – Ollama server

```bash
pip install "llmrouter[ollama] @ git+https://github.com/fortalbrz/llmrouter.git"
ollama serve & ollama pull qwen3:8b
llmrouter ask -p ollama -m qwen3:8b "hello"
```

* URL: `base_url=`, else `OLLAMA_SERVER` / `OLLAMA_HOST`, else `http://localhost:11434`.
* Model: `model=`, else `OLLAMA_MODEL`, else `qwen3:8b`. Surrounding whitespace is stripped.
* Supports `temperature` and `max_tokens` (`num_predict`).

### 7. `llamacpp` – llama.cpp `llama-server`

Talks to the server's OpenAI-compatible `/v1/chat/completions` endpoint. Start the server with the **`--jinja`**
option so the model's own chat template is used:

```bash
llama-server -m model.gguf --port 8080 --jinja
llmrouter ask -p llamacpp "hello"
```

* URL: `base_url=` / `LLAMACPP_SERVER` (default `http://localhost:8080`); bearer token from `LLAMACPP_API_KEY` when
  the server uses `--api-key`.
* `chat_template_kwargs={"enable_thinking": False}` forwards Jinja template variables.
* Let Python run the server for you (it waits for `/health`, stops on exit):

```python
from llmrouter import LlamaCppChat, LlamaCppServer

with LlamaCppServer("model.gguf", port=8080, extra_args=("-c", "8192", "-ngl", "99")) as server:
    chat = LlamaCppChat(base_url=server.base_url)
    print(chat.chat("hello"))
```

  `LlamaCppServer` passes `--jinja` by default and finds the binary via `LLAMACPP_CLI_PATH` or `PATH`.
  Recent llama.cpp builds enable Jinja by default; add `--no-jinja` to `extra_args` (and `jinja=False`) to disable it.

### Capability matrix

| Provider | System prompt | `temperature` | `max_tokens` | Streaming | Needs network |
|---|---|---|---|---|---|
| `claude-agent-token` | yes | ignored | ignored | yes | yes |
| `claude-agent-login` | yes | ignored | ignored | yes | yes |
| `anthropic` | yes | never sent | yes | yes | yes |
| `gemini` | yes | yes | yes | yes | yes |
| `gemini-cli` | yes (prefixed) | ignored | ignored | yes | yes |
| `ollama` | yes | yes | yes | yes | local |
| `llamacpp` | yes | yes | yes | yes | local |

> Using a Claude or Google *subscription* login from scripts is meant for **your own local automation**. Check the
> current terms of the respective service before using it in anything shared or commercial.

## Python API

```python
from llmrouter import (
    create_chat,
    complete,  # factory + one-shot
    detect_provider,
    resolve_provider,  # selection
    probe_provider,
    probe_providers,  # diagnostics (never raise)
    normalize_provider,
    provider_names,
    describe,
    Provider,
    PROVIDER_ORDER,
    BaseChat,
    LLMError,
    ProviderUnavailableError,
    NoProviderAvailableError,
    UnknownProviderError,
    # concrete classes: AnthropicChat, ClaudeAgentTokenChat, ClaudeAgentLoginChat, GeminiChat,
    #                   GeminiCliChat, OllamaChat, LlamaCppChat, LlamaCppServer
)
```

### `create_chat(provider=None, model=None, *, models=None, **kwargs) -> BaseChat`

| Argument | Meaning |
|---|---|
| `provider` | name/alias/`Provider`. `None`, `""`, `"auto"` → `LLMROUTER_PROVIDER`, then auto-detection |
| `model` | model for the selected provider (blank → env var → provider default) |
| `models` | `{provider: model}` map – use it with auto-detection, where the winner is unknown in advance; wins over `model` |
| `default_models` | `{provider: model}` application defaults; lowest precedence (below the provider's env var) |
| `**kwargs` | provider options: `base_url`, `timeout`, `fallbacks`, `chat_template_kwargs`, … (bad options → `LLMError`) |

```python
chat = create_chat(
    models={
        "anthropic": "claude-sonnet-5-5",
        "gemini": "gemini-3.5-flash",
        "ollama": "qwen3:8b",
    }
)  # whichever provider wins gets its own model
```

Model precedence (highest first): `models[provider]` → `model` → the provider's environment variable
(`OLLAMA_MODEL`, `CLAUDE_MODEL`, …) → `default_models[provider]` (your application's defaults) → the library default.

### `BaseChat`

| Member | Description |
|---|---|
| `chat(msg, temperature=0.7, max_tokens=None) -> str` | complete reply |
| `chat_stream(msg, temperature=0.7, max_tokens=None)` | generator of text chunks |
| `await achat(msg, ...)` | async wrapper (worker thread) |
| `set_system_message(text)` | set/replace the system prompt (first history entry) |
| `get_history()` / `reset_conversation()` | history copy / clear all |
| `verify_connection() -> bool` | live check (a tiny request; Ollama/llama.cpp only hit a health endpoint) |
| `check_available()` *(classmethod)* | free probe → `ProviderStatus(provider, available, detail)` |
| `model`, `provider`, `conversation_history` | attributes |

History rules: a turn is committed **only if the whole reply arrived**. If the backend fails, the reply is empty,
or you stop iterating a stream early, the user message is rolled back. Instances are **not thread-safe** – use one
per thread/worker (the class-level metadata is immutable).

### Diagnostics

```python
from llmrouter import probe_providers

for s in probe_providers():  # all seven, probed concurrently
    print(s.provider, s.available, s.detail)
```

## Command line

```text
llmrouter providers [--json]          probe every provider
llmrouter detect                      print the auto-detected provider (exit 1 if none)
llmrouter describe                    provider catalogue as JSON
llmrouter ask [PROMPT] [-p PROVIDER] [-m MODEL] [-s SYSTEM] [-t TEMP] [--max-tokens N] [--no-stream]
llmrouter -v ...                      debug logging on stderr (shows the selection)
python -m llmrouter ...               same thing
```

```bash
echo "Summarise this in one line" | llmrouter ask -p gemini
git diff | llmrouter ask -s "You are a code reviewer" -p claude-agent-login
```

Exit codes: `0` ok · `1` runtime failure (no provider, `LLMError`) · `2` usage error (e.g. empty prompt).

## Environment variables

| Variable | Used by | Purpose |
|---|---|---|
| `LLMROUTER_PROVIDER` | selection | provider to use when none is passed (`auto` = detect) |
| `CLAUDE_CODE_OAUTH_TOKEN` | claude-agent-token | OAuth token from `claude setup-token` |
| `CLAUDE_CLI_PATH` | claude-agent-* | path of the `claude` binary |
| `CLAUDE_AGENT_MODEL`, `CLAUDE_MODEL` | claude-agent-*, anthropic | default model |
| `ANTHROPIC_API_KEY` (`CLAUDE_TOKEN`) | anthropic | API key |
| `ANTHROPIC_MODEL` | anthropic | default model |
| `GEMINI_API_KEY` (`GOOGLE_API_KEY`) | gemini | API key |
| `GEMINI_MODEL` | gemini | default model |
| `GEMINI_CLI_PATH`, `GEMINI_CLI_TIMEOUT`, `GEMINI_CLI_HOME`, `GEMINI_CLI_MODEL` | gemini-cli | executable, timeout (s), home dir, model |
| `OLLAMA_SERVER` (`OLLAMA_HOST`), `OLLAMA_MODEL` | ollama | server URL, default model |
| `LLAMACPP_SERVER`, `LLAMACPP_MODEL`, `LLAMACPP_API_KEY`, `LLAMACPP_CLI_PATH` | llamacpp | server URL, model, bearer token, binary |

## Recipes

**Prefer local, fall back to cloud.** Auto-detection prefers cloud; pass an explicit order instead:

```python
from llmrouter import create_chat, detect_provider

chat = create_chat(detect_provider(["ollama", "llamacpp", "anthropic", "gemini"]))
```

**Choose the provider from your own CLI** – pass `None` when the user did not choose:

```python
import argparse
from llmrouter import create_chat

ap = argparse.ArgumentParser()
ap.add_argument("--provider")
ap.add_argument("--model")
args = ap.parse_args()
chat = create_chat(args.provider, args.model)  # provider None → auto-detect
```

**Async application.**

```python
reply = await chat.achat("hello")
```

**Batch / multi-core.** One chat per worker; results do not depend on worker count:

```python
from concurrent.futures import ThreadPoolExecutor
from llmrouter import complete

with ThreadPoolExecutor(8) as pool:
    answers = list(pool.map(lambda p: complete(p, provider="ollama"), prompts))
```

**Resilient batch** – log and continue instead of aborting:

```python
import logging
from llmrouter import LLMError, complete

log = logging.getLogger(__name__)


def safe(prompt: str) -> str | None:
    try:
        return complete(prompt)
    except LLMError:
        log.exception("LLM call failed for %r", prompt[:40])
        return None
```

**Unit-test code that uses llmrouter** – subclass `BaseChat`:

```python
from llmrouter import BaseChat, Provider, ProviderStatus


class FakeChat(BaseChat):
    provider = Provider.OLLAMA

    @classmethod
    def check_available(cls):
        return ProviderStatus(cls.provider, True, "fake")

    def _stream(self, messages, temperature, max_tokens):
        yield "canned reply"
```

**Add your own provider.** Subclass `BaseChat`, implement `check_available()` and `_stream()`; use it directly
(auto-detection only knows the seven built-ins).

## Errors and resilience

```text
LLMError                              base of everything raised by llmrouter
├── ProviderUnavailableError          missing SDK / credential / binary / server
│   └── NoProviderAvailableError      auto-detection found nothing (.statuses has every reason)
└── UnknownProviderError (+ValueError) name matches no provider or alias
```

* Backend exceptions are wrapped in `LLMError` with the original as `__cause__`.
* An empty reply is an error (so a blocked or failed generation is never returned as `""`).
* Probes (`probe_provider`, `check_available`) **never raise**; they return `available=False` plus the reason.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `NoProviderAvailableError` | run `llmrouter providers`; each line says what is missing |
| auto-detect picks a paid provider you did not want | set `LLMROUTER_PROVIDER=ollama` (or pass `provider=`) |
| `claude-agent-login` says "not logged in" though `claude` works | an exported `ANTHROPIC_API_KEY` is *not* a login; run `claude auth login` |
| Gemini CLI "found but not signed in" | run `gemini` once and complete the browser sign-in |
| `ProviderUnavailableError … pip install 'llmrouter[…]'` | install the named extra |
| Ollama "not reachable" | `ollama serve`; check `OLLAMA_SERVER` |
| llama.cpp "still loading the model" | wait – `/health` returns 503 until the model is loaded |
| Anthropic `400 … temperature` | not applicable – llmrouter never sends it |
| Windows: `gemini.cmd` not found | set `GEMINI_CLI_PATH` to the full path |

## Using llmrouter in another project

Depend on it straight from GitHub (pin a tag/commit for reproducibility):

```toml
# pyproject.toml
dependencies = [
    "llmrouter[all] @ git+https://github.com/fortalbrz/llmrouter.git@main",
]
```

Pattern used by the reference consumer (Apex Music Machine): keep **one** thin module that turns your CLI
`--provider/--model` options into `create_chat(provider or None, model or None, models={...})`, and never branch on
provider names in application code.

## Development

```bash
uv sync --all-extras          # runtime extras + dev tools
uv run ruff format .
uv run ruff check . --fix
uv run pyrefly check
uv run pytest                 # coverage gate: 90 %
```

Layout: `base.py` (contract) · `registry.py` (names, order, probing, factory) · `providers/` (one module per
backend) · `bridge.py` (async→sync) · `cli.py`. See [`AGENTS.md`](AGENTS.md) for contribution rules.

## Verification status

The 202-test suite exercises every provider against fakes (no network, no credentials) and real child processes for
the Gemini CLI backend. Live-verified on a development machine: provider probing and an end-to-end Ollama chat.
The remaining live paths (Claude Agent SDK tiers, Anthropic API incl. refusal fallback, `google-genai`, a signed-in
Gemini CLI, a running `llama-server`) are covered by tests against the documented SDK/CLI interfaces but need your
own credentials to confirm – please open an issue if one misbehaves.

## License

MIT – see [`LICENSE`](LICENSE).

[Claude Agent SDK]: https://code.claude.com/docs/en/agent-sdk/python
