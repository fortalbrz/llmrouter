"""Command-line interface: ``pyllmrouter providers | detect | describe | ask | embed``.

Exit codes: 0 success, 1 runtime failure (no provider, LLM error), 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import TYPE_CHECKING

from pyllmrouter.errors import LLMError
from pyllmrouter.registry import (
    create_chat,
    create_embedder,
    describe,
    detect_provider,
    embedding_provider_names,
    probe_embedders,
    probe_providers,
    provider_names,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def _out(text: str = "") -> None:
    """Write a line to standard output.

    Args:
        text: Line content.
    """
    sys.stdout.write(text + "\n")


def _err(text: str) -> None:
    """Write a line to standard error.

    Args:
        text: Line content.
    """
    sys.stderr.write(text + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(prog="pyllmrouter", description="Chat with any LLM backend through one interface.")
    parser.add_argument("-v", "--verbose", action="store_true", help="log provider selection details to stderr")
    sub = parser.add_subparsers(dest="command", required=True)

    providers = sub.add_parser("providers", help="probe every provider and show availability")
    providers.add_argument("--json", action="store_true", help="machine-readable output")
    providers.add_argument(
        "--embeddings", action="store_true", help="probe the embedding backends instead of the chat ones"
    )

    sub.add_parser("detect", help="print the auto-detected provider (exit 1 if none)")
    sub.add_parser("describe", help="print provider metadata as JSON (for tools and LLM agents)")

    ask = sub.add_parser("ask", help="send one prompt (argument or stdin) and print the reply")
    ask.add_argument("prompt", nargs="?", help="prompt text; read from stdin when omitted")
    ask.add_argument("-p", "--provider", help=f"one of: {', '.join(provider_names())} (default: auto-detect)")
    ask.add_argument("-m", "--model", help="model for the selected provider")
    ask.add_argument("-s", "--system", help="system prompt")
    ask.add_argument("-t", "--temperature", type=float, default=0.7, help="sampling temperature (default 0.7)")
    ask.add_argument("--max-tokens", type=int, default=None, help="maximum reply tokens")
    ask.add_argument("--no-stream", action="store_true", help="print the reply once, when complete")

    embed = sub.add_parser("embed", help="embed texts (arguments or stdin lines) and print the vectors as JSON")
    embed.add_argument("texts", nargs="*", help="texts to embed; one per stdin line when omitted")
    embed.add_argument(
        "-p", "--provider", help=f"one of: {', '.join(embedding_provider_names())} (default: auto-detect)"
    )
    embed.add_argument("-m", "--model", help="embedding model for the selected provider")
    embed.add_argument("--summary", action="store_true", help="print provider, model and dimensions, not the vectors")
    return parser


def _cmd_providers(as_json: bool, embeddings: bool = False) -> int:
    """Print the probe table.

    Args:
        as_json: Emit JSON instead of a text table.
        embeddings: Probe the embedding backends instead of the chat ones.

    Returns:
        Exit code.
    """
    statuses = probe_embedders() if embeddings else probe_providers()
    if as_json:
        _out(json.dumps([s.to_dict() for s in statuses], indent=2))
        return 0
    for index, status in enumerate(statuses, start=1):
        mark = "OK " if status.available else "-- "
        _out(f"{index}. [{mark}] {status.provider.value:<20} {status.detail}")
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    """Run the ``embed`` command.

    Args:
        args: Parsed arguments.

    Returns:
        Exit code.
    """
    texts = list(args.texts) or [line for line in sys.stdin.read().splitlines() if line.strip()]
    if not texts:
        _err("pyllmrouter embed: no text given")
        return 2
    embedder = create_embedder(args.provider, args.model)
    vectors = embedder.embed(texts)
    if args.summary:
        _out(json.dumps({"signature": embedder.signature, "count": len(vectors), "dimensions": len(vectors[0])}))
    else:
        _out(json.dumps({"signature": embedder.signature, "vectors": vectors}))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    """Run the ``ask`` command.

    Args:
        args: Parsed arguments.

    Returns:
        Exit code.
    """
    prompt = args.prompt if args.prompt is not None else sys.stdin.read()
    if not prompt.strip():
        _err("pyllmrouter ask: empty prompt")
        return 2
    chat = create_chat(args.provider, args.model)
    if args.system:
        chat.set_system_message(args.system)
    if args.no_stream:
        _out(chat.chat(prompt, args.temperature, args.max_tokens))
        return 0
    for token in chat.chat_stream(prompt, args.temperature, args.max_tokens):
        sys.stdout.write(token)
        sys.stdout.flush()
    _out()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``pyllmrouter`` command.

    Args:
        argv: Argument vector without the program name (``None`` = ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    if args.verbose:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
        package_logger = logging.getLogger("pyllmrouter")
        package_logger.addHandler(handler)
        package_logger.setLevel(logging.DEBUG)
    try:
        if args.command == "providers":
            return _cmd_providers(args.json, args.embeddings)
        if args.command == "detect":
            _out(detect_provider().value)
            return 0
        if args.command == "describe":
            _out(json.dumps(describe(), indent=2))
            return 0
        if args.command == "embed":
            return _cmd_embed(args)
        return _cmd_ask(args)
    except LLMError as exc:
        _err(f"pyllmrouter: {exc}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
