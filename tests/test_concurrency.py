"""Thread-safety and asyncio behaviour of BaseChat (the contract documented in pyllmrouter.base)."""

from __future__ import annotations

import asyncio
import gc
import threading
import time
from typing import TYPE_CHECKING, ClassVar

import pytest

from pyllmrouter import registry
from pyllmrouter.base import BaseChat, Message, Provider, ProviderStatus
from pyllmrouter.errors import ChatBusyError, InvalidRequestError, LLMError
from tests.conftest import FakeChat

if TYPE_CHECKING:
    from collections.abc import Iterator


def roles(chat: BaseChat) -> list[str]:
    return [m["role"] for m in chat.get_history()]


class TestSharedChatAcrossThreads:
    def test_turns_are_serialised_and_history_is_never_interleaved(self):
        chat = FakeChat(script=["a", "b", "c"], delay=0.002)
        errors: list[BaseException] = []

        def worker(worker_id: int) -> None:
            try:
                for turn in range(3):
                    assert chat.chat(f"w{worker_id}-t{turn}") == "abc"
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert not errors
        assert chat.max_inflight == 1  # the backend never saw two turns at once
        history = chat.get_history()
        assert len(history) == 8 * 3 * 2
        assert roles(chat) == ["user", "assistant"] * 24  # strictly alternating: no interleaving
        users = [m["content"] for m in history if m["role"] == "user"]
        assert len(set(users)) == 24  # every message exactly once

    def test_each_turn_sees_all_previous_turns(self):
        chat = FakeChat(script=["x"], delay=0.001)
        threads = [threading.Thread(target=chat.chat, args=(f"m{i}",)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        sizes = sorted(len(messages) for messages, _t, _m in chat.calls)
        assert sizes == [1, 3, 5, 7, 9, 11]  # strictly growing snapshots

    def test_separate_chats_do_run_in_parallel(self):
        barrier = threading.Barrier(4, timeout=10)

        class Rendezvous(FakeChat):
            def _stream(self, messages, temperature, max_tokens):
                barrier.wait()  # only passes if all four streams are in flight simultaneously
                yield "ok"

        chats = [Rendezvous() for _ in range(4)]
        results: list[str] = []
        threads = [threading.Thread(target=lambda c=c: results.append(c.chat("q"))) for c in chats]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert results == ["ok"] * 4

    def test_lock_is_released_after_a_failed_turn(self):
        chat = FakeChat(script=RuntimeError("boom"))
        for _ in range(3):
            with pytest.raises(LLMError):
                chat.chat("q")
        chat.script = ["fine"]
        assert chat.chat("q") == "fine"

    def test_get_history_never_blocks_during_a_turn(self):
        chat = FakeChat(script=["a", "b"], delay=0.3)
        stream = chat.chat_stream("q")
        assert next(stream) == "a"
        start = time.monotonic()
        snapshot = chat.get_history()
        assert time.monotonic() - start < 0.2
        assert snapshot[-1] == {"role": "user", "content": "q"}  # the pending turn is visible
        stream.close()


class TestSameThreadReentry:
    def test_open_stream_blocks_reentry_instead_of_deadlocking(self):
        chat = FakeChat(script=["a", "b"])
        stream = chat.chat_stream("first")
        next(stream)
        with pytest.raises(ChatBusyError, match="already has an open turn"):
            chat.chat("second")
        with pytest.raises(ChatBusyError):
            chat.set_system_message("s")
        with pytest.raises(ChatBusyError):
            chat.reset_conversation()
        stream.close()
        assert chat.chat("third") == "ab"  # fine once the first stream is closed
        assert roles(chat) == ["user", "assistant"]

    def test_busy_error_is_an_llm_error(self):
        assert issubclass(ChatBusyError, LLMError)


class TestOtherThreadsWait:
    def test_mutators_wait_for_the_running_turn(self):
        chat = FakeChat(script=["a", "b"])
        stream = chat.chat_stream("q")
        next(stream)
        done = threading.Event()

        def mutate() -> None:
            chat.set_system_message("late system prompt")
            done.set()

        thread = threading.Thread(target=mutate)
        thread.start()
        assert not done.wait(0.3)  # still waiting for the open turn
        assert list(stream) == ["b"]  # finishing the turn releases the lock
        assert done.wait(10)
        thread.join(10)
        assert chat.get_history()[0] == {"role": "system", "content": "late system prompt"}

    def test_reset_waits_then_clears(self):
        chat = FakeChat(script=["a", "b"])
        stream = chat.chat_stream("q")
        next(stream)
        thread = threading.Thread(target=chat.reset_conversation)
        thread.start()
        time.sleep(0.2)
        assert thread.is_alive()
        stream.close()
        thread.join(10)
        assert chat.get_history() == []


class TestAbandonedStreams:
    def test_garbage_collected_generator_releases_the_lock_and_rolls_back(self):
        chat = FakeChat(script=["a", "b"])
        stream = chat.chat_stream("lost")
        next(stream)
        del stream
        gc.collect()
        assert chat.get_history() == []  # dangling user turn removed
        assert chat.chat("again") == "ab"  # and the lock is free

    def test_rollback_removes_the_exact_entry_not_an_equal_one(self):
        chat = FakeChat()
        earlier: Message = {"role": "user", "content": "same"}
        chat.conversation_history = [earlier]
        entry: Message = {"role": "user", "content": "same"}
        chat.conversation_history.append(entry)
        chat._rollback(entry)
        assert chat.conversation_history == [earlier]
        assert chat.conversation_history[0] is earlier
        chat._rollback(entry)  # already gone: harmless
        assert len(chat.conversation_history) == 1


class TestRegistryIsThreadSafe:
    def test_concurrent_create_and_probe(self):
        errors: list[BaseException] = []
        models: list[str] = []

        def hammer() -> None:
            try:
                for _ in range(20):
                    chat = registry.create_chat("ollama", "m", base_url="http://localhost:1")
                    models.append(chat.model)
                    assert registry.normalize_provider("llama.cpp") is Provider.LLAMACPP
                    assert registry.describe()["selection"]["order"][0] == "claude-agent-token"
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=hammer) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not errors
        assert models == ["m"] * (16 * 20)

    def test_concurrent_probes_return_independent_results(self, monkeypatch):
        monkeypatch.setattr(
            registry, "probe_provider", lambda p: ProviderStatus(registry.normalize_provider(p), True, "x")
        )
        results: list[int] = []
        threads = [threading.Thread(target=lambda: results.append(len(registry.probe_providers()))) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert results == [len(registry.PROVIDER_ORDER)] * 8


def run(coro):
    return asyncio.run(coro)


class TestAsyncApi:
    def test_achat_returns_the_reply_and_commits_history(self):
        chat = FakeChat()
        assert run(chat.achat("hi")) == "hello world"
        assert roles(chat) == ["user", "assistant"]

    def test_achat_stream_yields_chunks(self):
        chat = FakeChat()

        async def main():
            return [c async for c in chat.achat_stream("hi")]

        assert run(main()) == ["hello", " world"]

    def test_arguments_are_forwarded(self):
        chat = FakeChat()
        run(chat.achat("hi", temperature=0.1, max_tokens=7))
        _, temperature, max_tokens = chat.calls[0]
        assert (temperature, max_tokens) == (0.1, 7)

    def test_errors_propagate_and_roll_back(self):
        chat = FakeChat(script=RuntimeError("boom"))
        with pytest.raises(LLMError, match="boom"):
            run(chat.achat("hi"))
        assert chat.get_history() == []

    def test_validation_errors_propagate(self):
        with pytest.raises(InvalidRequestError):
            run(FakeChat().achat("   "))

    def test_works_while_other_coroutines_run_and_never_blocks_the_loop(self):
        chat = FakeChat(script=["a"] * 5, delay=0.1)  # ~0.5 s of backend work

        async def main():
            ticks = 0

            async def ticker():
                nonlocal ticks
                while True:
                    await asyncio.sleep(0.01)
                    ticks += 1

            task = asyncio.create_task(ticker())
            reply = await chat.achat("hi")
            task.cancel()
            return reply, ticks

        reply, ticks = run(main())
        assert reply == "aaaaa"
        assert ticks >= 15  # a blocked loop would have produced ~0-1 ticks

    def test_many_chats_run_concurrently(self):
        chats = [FakeChat(script=["x"] * 4, delay=0.05) for _ in range(12)]  # serial would take 2.4 s

        async def main():
            start = time.monotonic()
            replies = await asyncio.gather(*(c.achat("q") for c in chats))
            return replies, time.monotonic() - start

        replies, elapsed = run(main())
        assert replies == ["xxxx"] * 12
        assert elapsed < 1.5

    def test_same_chat_from_many_tasks_is_serialised_and_coherent(self):
        chat = FakeChat(script=["a", "b"], delay=0.005)

        async def main():
            return await asyncio.gather(*(chat.achat(f"m{i}") for i in range(10)))

        assert run(main()) == ["ab"] * 10
        assert chat.max_inflight == 1
        assert roles(chat) == ["user", "assistant"] * 10

    def test_each_event_loop_thread_can_use_its_own_chat(self):
        results: list[str] = []
        threads = [
            threading.Thread(target=lambda: results.append(run(FakeChat(script=["ok"]).achat("q")))) for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert results == ["ok"] * 4

    def test_async_helpers_in_the_registry(self, monkeypatch):
        chat = FakeChat()
        monkeypatch.setattr(registry, "create_chat", lambda *_a, **_k: chat)
        assert run(registry.acomplete("hi", system="be brief")) == "hello world"
        assert chat.calls[0][0][0] == {"role": "system", "content": "be brief"}
        assert run(registry.acreate_chat("ollama")) is chat

        monkeypatch.setattr(registry, "detect_provider", lambda order=None: Provider.OLLAMA)
        assert run(registry.adetect_provider()) is Provider.OLLAMA

        monkeypatch.setattr(
            registry, "probe_provider", lambda p: ProviderStatus(registry.normalize_provider(p), True, "x")
        )
        assert len(run(registry.aprobe_providers(["ollama", "gemini"]))) == 2


class TestAsyncCancellation:
    def test_cancelling_a_task_rolls_back_and_frees_the_chat(self):
        chat = FakeChat(script=["a"] * 50, delay=0.02)

        async def main():
            got_first = asyncio.Event()

            async def consume():
                async for _chunk in chat.achat_stream("long"):
                    got_first.set()

            task = asyncio.create_task(consume())
            await asyncio.wait_for(got_first.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # by the time the cancellation completed, the turn was rolled back and the lock released
            assert chat.get_history() == []
            chat.script = ["done"]
            return await chat.achat("next")

        assert run(main()) == "done"
        assert roles(chat) == ["user", "assistant"]

    def test_leaving_the_async_for_early_is_clean(self):
        chat = FakeChat(script=["a", "b", "c"], delay=0.01)

        async def main():
            agen = chat.achat_stream("q")
            first = await anext(agen)
            await agen.aclose()
            return first

        assert run(main()) == "a"
        assert chat.get_history() == []
        assert chat.inflight == 0

    def test_loop_shutdown_with_an_unfinished_stream_does_not_leak_the_lock(self):
        chat = FakeChat(script=["a"] * 100, delay=0.01)

        async def main():
            agen = chat.achat_stream("q")
            await anext(agen)
            return agen  # abandoned: asyncio.run's shutdown_asyncgens must close it

        run(main())
        deadline = time.monotonic() + 5
        while chat.inflight and time.monotonic() < deadline:
            time.sleep(0.01)
        assert chat.inflight == 0
        assert chat.get_history() == []
        chat.script = ["ok"]
        assert chat.chat("q") == "ok"

    def test_cancelled_waiter_does_not_poison_the_chat(self):
        chat = FakeChat(script=["a"] * 20, delay=0.02)

        async def main():
            first = asyncio.create_task(chat.achat("first"))
            await asyncio.sleep(0.05)  # first holds the turn lock
            second = asyncio.create_task(chat.achat("second"))
            await asyncio.sleep(0.05)  # second is queued on the lock in its worker thread
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            return await first

        assert run(main()) == "a" * 20
        assert roles(chat) == ["user", "assistant"]  # the cancelled waiter never committed anything
        assert chat.attempts == 1  # ...and never even sent a request to the backend


class _Slow(BaseChat):
    provider: ClassVar[Provider] = Provider.OLLAMA

    @classmethod
    def check_available(cls) -> ProviderStatus:
        return ProviderStatus(cls.provider, True, "x")

    def _stream(self, messages: list[Message], temperature: float | None, max_tokens: int | None) -> Iterator[str]:
        yield "ok"


def test_chat_instances_do_not_share_locks():
    a, b = _Slow(), _Slow()
    assert a._turn_lock is not b._turn_lock
    assert a._history_lock is not b._history_lock
