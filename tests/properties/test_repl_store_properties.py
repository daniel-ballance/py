"""Stateful model of InMemoryCodeModeReplStore: isolation, deletion fencing and bounds."""

import asyncio
from collections.abc import Awaitable
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule
from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.core.agent.tools import InMemoryCodeModeReplStore, ObserveTools

# "x" is both a conversation and a child id: ids are caller supplied, so they may collide.
THREADS = ("x", "y", "z", "  ")
CHILD_OWNERS = {"x": "y", "c": "z", "anonymous": "  "}
MAX_STATE, MAX_TOTAL, MAX_THREADS = 8, 6, 3


@dataclass(eq=False)
class _Run:
    """One in-flight agent run, held open so a save can arrive after other operations."""

    conversation: str
    child: str | None
    owner: str
    context: Context
    started: int
    release: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[object] | None = None


class ReplStoreMachine(RuleBasedStateMachine):
    """Compare the store with a model that remembers who wrote each value, and when."""

    def __init__(self) -> None:
        super().__init__()
        self.loop = asyncio.new_event_loop()
        self.store = InMemoryCodeModeReplStore(
            max_threads=MAX_THREADS,
            max_state_bytes=MAX_STATE,
            max_total_bytes=MAX_TOTAL,
            delegation=True,
        )
        self.observer = ObserveTools(delegation=True, repl_store=self.store)
        self.runs: list[_Run] = []
        self.clock = 0
        self.discarded: dict[str, int] = {}
        self.written: dict[bytes, _Run] = {}
        self.latest: dict[tuple[str, str | None], bytes] = {}

    def teardown(self) -> None:
        for run in self.runs:
            run.release.set()
        try:
            for run in self.runs:
                if run.task is not None:
                    self.loop.run_until_complete(run.task)
        finally:
            self.loop.close()

    def _call[T](self, run: _Run, operation: Awaitable[T]) -> T:
        async def _await() -> T:
            return await operation

        records = {
            run.child: SimpleNamespace(id=run.child, conversation_id=run.owner, parent_id=None)
        }
        owner = SimpleNamespace(records=records)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(DelegationTasks, "child_id", staticmethod(lambda: run.child))
            mp.setattr(DelegationTasks, "current", staticmethod(lambda: owner))
            return self.loop.run_until_complete(
                self.loop.create_task(_await(), context=run.context)
            )

    def _ctx(self, run: _Run) -> RunContext[None]:
        return RunContext(
            deps=None, model=TestModel(), usage=RunUsage(), conversation_id=run.conversation
        )

    def _stale(self, run: _Run) -> bool:
        return self.discarded.get(run.owner, -1) >= run.started

    @rule(thread=st.sampled_from(THREADS))
    def start_thread_run(self, thread: str) -> None:
        self._start(_Run(thread, None, thread, copy_context(), self.clock))

    @rule(child=st.sampled_from(sorted(CHILD_OWNERS)))
    def start_child_run(self, child: str) -> None:
        self._start(_Run(child, child, CHILD_OWNERS[child], copy_context(), self.clock))

    def _start(self, run: _Run) -> None:
        self.clock += 1
        entered = asyncio.Event()

        async def _open() -> None:
            async def _handler() -> AgentRunResult[object]:
                entered.set()
                await run.release.wait()
                return cast("Any", None)

            await self.observer.wrap_run(self._ctx(run), handler=_handler)

        async def _launch() -> None:
            run.task = asyncio.get_running_loop().create_task(_open(), context=run.context)
            await entered.wait()

        self._call(run, _launch())
        self.runs.append(run)

    @precondition(lambda self: self.runs)
    @rule(data=st.data(), size=st.integers(3, MAX_STATE))
    def save(self, data: st.DataObject, size: int) -> None:
        run = data.draw(st.sampled_from(self.runs))
        value = f"{len(self.written):03d}".encode().ljust(size, b".")
        self.written[value] = run
        self._call(run, self.store.save(self._ctx(run), value))
        if self._stale(run):
            return
        self.latest[run.conversation, run.child] = value
        if run.owner.strip() and size <= MAX_TOTAL:
            assert value in self.store._entries.values(), "a live run's save was silently dropped"

    @precondition(lambda self: self.runs)
    @rule(data=st.data())
    def load(self, data: st.DataObject) -> None:
        run = data.draw(st.sampled_from(self.runs))
        value = self._call(run, self.store.load(self._ctx(run)))
        if value is None:
            return
        writer = self.written[value]
        assert (writer.conversation, writer.child) == (run.conversation, run.child), (
            "a run read state written under another identity"
        )
        assert not self._stale(writer), "state written before a delete came back"
        assert value == self.latest[run.conversation, run.child], "an older snapshot came back"

    @rule(thread=st.sampled_from(THREADS))
    def discard(self, thread: str) -> None:
        self.store.discard(thread)
        self.discarded[thread] = self.clock
        self.clock += 1
        for key in [k for k in self.latest if self.written[self.latest[k]].owner == thread]:
            del self.latest[key]

    @rule()
    def discard_many_unrelated(self) -> None:
        for _ in range(MAX_THREADS * 5):
            self.clock += 1
            self.store.discard(f"other-{self.clock}")

    @invariant()
    def only_live_bounded_state_is_kept(self) -> None:
        kept = list(self.store._entries.values())
        assert len(kept) <= MAX_THREADS
        assert sum(map(len, kept)) <= MAX_TOTAL, "the total byte limit was exceeded"
        for value in kept:
            writer = self.written[value]
            assert writer.owner.strip(), "an anonymous conversation left state behind"
            assert not self._stale(writer), "a late save outlived its deleted conversation"


TestReplStoreMachine = pytest.mark.property(ReplStoreMachine.TestCase)
TestReplStoreMachine.settings = settings(max_examples=300, stateful_step_count=20, deadline=None)
