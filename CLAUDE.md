# CLAUDE.md

All collaboration guidelines live in **[AGENTS.md](AGENTS.md)**. Project overview for LLMs: [llms.txt](llms.txt).

CI fix order: `uv run ruff format .` → `uv run ruff check . --fix` → `uv run pyrefly check` → `uv run pytest`.
