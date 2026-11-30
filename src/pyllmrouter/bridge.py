"""Bridges between synchronous and asynchronous iteration.

* :func:`iterate_async` drains an *async* generator from synchronous code (the Claude Agent SDK
  is asyncio-only).
* :func:`aiterate_sync` drains a *synchronous* generator from asyncio code without blocking the
  event loop (every chat backend is implemented synchronously).

Both run the producer on a private daemon thread with its own lifetime, are safe to cancel, and
always close the producer in the thread that owns it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import queue
import threading
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator, Iterator

T = TypeVar("T")

logger = logging.getLogger(__name__)

_ITEM, _ERROR, _DONE = "item", "error", "done"
_JOIN_TIMEOUT_S = 5.0


def iterate_async(factory: Callable[[], AsyncGenerator[T, None]]) -> Generator[T, None, None]:
    """Consume an async generator from synchronous code.

    The async generator is created and driven entirely on a worker thread with its own event
    loop. Closing the returned generator early (``break`` / ``.close()``) cancels the worker.

    Args:
        factory: Zero-argument callable returning the async generator to drain.

    Yields:
        Each item produced by the async generator, in order.

    Exceptions raised by the async generator are re-raised in the caller's thread.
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

    worker = threading.Thread(target=lambda: asyncio.run(consume()), name="pyllmrouter-bridge", daemon=True)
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
        worker.join(timeout=_JOIN_TIMEOUT_S)


async def aiterate_sync(factory: Callable[[threading.Event], Iterator[T]]) -> AsyncGenerator[T, None]:
    """Consume a synchronous iterator from asyncio code without blocking the event loop.

    The iterator is created, advanced and closed on a dedicated daemon thread (not the loop's
    default executor, so long streams cannot starve it). If the consumer stops early, is
    cancelled, or the loop goes away, the worker is told to stop, closes the iterator itself
    (so generator ``finally`` blocks - history rollback, lock release - run) and exits.

    Args:
        factory: Called on the worker thread with a ``threading.Event`` that is set when the consumer
            cancels or stops early; it returns the iterator to drain. Work that is still queued (for
            example waiting on a lock) can check the event and skip itself.

    Yields:
        Each item produced by the iterator, in order.

    Exceptions raised by the iterator are re-raised in the awaiting task.
    """
    loop = asyncio.get_running_loop()
    results: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
    stop = threading.Event()

    def post(kind: str, payload: object) -> None:
        try:
            loop.call_soon_threadsafe(results.put_nowait, (kind, payload))
        except RuntimeError:  # the event loop is closed: nobody is listening any more
            stop.set()

    def work() -> None:
        iterator: Iterator[T] | None = None
        try:
            iterator = factory(stop)
            for item in iterator:
                if stop.is_set():
                    break
                post(_ITEM, item)
        except BaseException as exc:
            post(_ERROR, exc)
        else:
            post(_DONE, None)
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    logger.debug("closing the bridged iterator failed", exc_info=True)

    worker = threading.Thread(target=work, name="pyllmrouter-async-bridge", daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = await results.get()
            if kind == _ITEM:
                yield payload  # type: ignore[misc]
            elif kind == _ERROR:
                raise payload  # type: ignore[misc]
            else:
                return
    finally:
        stop.set()
        if worker.is_alive():
            # Let the worker unwind (rollback, unlock) before we report completion, without
            # blocking the loop; shield so a second cancellation cannot orphan the join.
            await asyncio.shield(loop.run_in_executor(None, worker.join, _JOIN_TIMEOUT_S))
