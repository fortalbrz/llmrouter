"""Bridge an async generator into a synchronous iterator.

The Claude Agent SDK is asyncio-only. This helper runs the async stream on a private
event loop in a worker thread, so synchronous callers (and callers that already sit
inside a running event loop, e.g. Jupyter) can consume it as a plain generator.
"""

from __future__ import annotations

import asyncio
import contextlib
import queue
import threading
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator

T = TypeVar("T")

_ITEM, _ERROR, _DONE = "item", "error", "done"


def iterate_async(factory: Callable[[], AsyncGenerator[T, None]]) -> Generator[T, None, None]:
    """Consume an async iterator from synchronous code.

    The async iterator is created and driven entirely on the worker thread. Closing the
    returned generator early (``break`` / ``.close()``) cancels the worker cleanly.

    Args:
        factory: Zero-argument callable returning the async iterator to drain.

    Yields:
        Each item produced by the async iterator, in order.

    Exceptions raised by the async iterator are re-raised in the caller's thread.
    """
    results: queue.Queue[tuple[str, object]] = queue.Queue()
    stop = threading.Event()

    async def consume() -> None:
        try:
            async with contextlib.aclosing(factory()) as stream:
                async for item in stream:
                    if stop.is_set():
                        break
                    results.put((_ITEM, item))
        except BaseException as exc:
            results.put((_ERROR, exc))
        else:
            results.put((_DONE, None))

    worker = threading.Thread(target=lambda: asyncio.run(consume()), name="llmrouter-bridge", daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = results.get()
            if kind == _ITEM:
                yield payload  # type: ignore[misc]
            elif kind == _ERROR:
                raise payload  # type: ignore[misc]
            else:
                return
    finally:
        stop.set()
        worker.join(timeout=5)
