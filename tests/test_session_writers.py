"""Deterministic tests for cross-runtime session writer exclusivity and store identity."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import ClassVar

import pytest
from ag_ui.core import BaseEvent, EventType
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.step_persistence import InMemoryStepStore, SqliteStepStore, StepStore

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session.store import load_thread_history
from py_agent.protocol import ConcurrentRunError, RunRequest


def _settings(workspace: Path, *, session_db: Path | None = None) -> PySettings:
    workspace.mkdir(parents=True, exist_ok=True)
    return PySettings(
        workspace=workspace,
        session_db=session_db,
        no_plugins=True,
        enabled_plugins=(),
        reasoning_effort=False,
        project_trusted=True,
    )


def _echo_model(reply: str = "ok") -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


def _gated_model(
    entered: asyncio.Event, release: asyncio.Event, reply: str = "ok"
) -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        entered.set()
        await asyncio.wait_for(release.wait(), timeout=5)
        yield reply

    return FunctionModel(stream_function=_stream)


async def _collect_turn(
    runtime: LocalRuntime, thread_id: str, prompt: str, events: list[BaseEvent]
) -> None:
    stream = runtime.run_stream(RunRequest(thread_id=thread_id, prompt=prompt))
    try:
        events.extend([event async for event in stream])
    finally:
        if isinstance(stream, AsyncGenerator):
            await stream.aclose()


async def _drain_turn(runtime: LocalRuntime, thread_id: str, prompt: str) -> list[BaseEvent]:
    events: list[BaseEvent] = []
    await _collect_turn(runtime, thread_id, prompt, events)
    return events


def _transcript_texts(messages: list[ModelMessage]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            out.extend(
                ("user", str(part.content))
                for part in message.parts
                if isinstance(part, UserPromptPart)
            )
        elif isinstance(message, ModelResponse):
            out.extend(
                ("assistant", part.content) for part in message.parts if isinstance(part, TextPart)
            )
    return out


async def _expect_conflict(
    runtime: LocalRuntime, thread_id: str, prompt: str = "contend"
) -> ConcurrentRunError:
    events: list[BaseEvent] = []
    with pytest.raises(ConcurrentRunError) as exc_info:
        await _collect_turn(runtime, thread_id, prompt, events)
    assert events == []
    return exc_info.value


async def test_shared_thread_rejects_second_runtime(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "shared.db"
    entered_a, release_a = asyncio.Event(), asyncio.Event()
    b_calls = 0
    b_seen: list[list[ModelMessage]] = []

    async def _stream_b(messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        nonlocal b_calls
        b_calls += 1
        b_seen.append(list(messages))
        yield "reply-B"

    rt_a = LocalRuntime(
        _settings(ws, session_db=db),
        model=_gated_model(entered_a, release_a, reply="reply-A"),
    )
    rt_b = LocalRuntime(
        _settings(ws, session_db=db),
        model=FunctionModel(stream_function=_stream_b),
    )

    async with rt_a, rt_b:
        task_a = asyncio.create_task(_drain_turn(rt_a, "shared", "first-A"))
        b_events: list[BaseEvent] = []
        error: ConcurrentRunError | None = None
        try:
            await asyncio.wait_for(entered_a.wait(), timeout=5)
            try:
                await _collect_turn(rt_b, "shared", "second-B", b_events)
            except ConcurrentRunError as exc:
                error = exc
            assert b_calls == 0, "overlapping runtime reached the model"
            assert b_events == []
            assert error is not None
            assert "already has an active run" in str(error)
        finally:
            release_a.set()
            a_events = await asyncio.wait_for(task_a, timeout=5)

        assert a_events[-1].type == EventType.RUN_FINISHED
        retry_events = await _drain_turn(rt_b, "shared", "second-B")
        assert retry_events[-1].type == EventType.RUN_FINISHED

    assert b_calls == 1
    assert _transcript_texts(b_seen[0])[:2] == [("user", "first-A"), ("assistant", "reply-A")]
    history = await load_thread_history(SqliteStepStore(database=db), "shared")
    assert history is not None
    assert _transcript_texts(history) == [
        ("user", "first-A"),
        ("assistant", "reply-A"),
        ("user", "second-B"),
        ("assistant", "reply-B"),
    ]


async def test_independent_threads_and_databases_run_concurrently(tmp_path: Path) -> None:
    db1, db2 = tmp_path / "db1.db", tmp_path / "db2.db"
    entered, release = asyncio.Event(), asyncio.Event()
    rt_a = LocalRuntime(
        _settings(tmp_path / "ws-a", session_db=db1),
        model=_gated_model(entered, release, reply="a"),
    )
    rt_other_thread = LocalRuntime(
        _settings(tmp_path / "ws-b", session_db=db1), model=_echo_model("other-thread")
    )
    rt_other_db = LocalRuntime(
        _settings(tmp_path / "ws-c", session_db=db2), model=_echo_model("other-db")
    )

    async with rt_a, rt_other_thread, rt_other_db:
        task_a = asyncio.create_task(_drain_turn(rt_a, "shared", "hold"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            other_thread_events = await _drain_turn(rt_other_thread, "other", "go")
            other_db_events = await _drain_turn(rt_other_db, "shared", "go")
            assert other_thread_events[-1].type == EventType.RUN_FINISHED
            assert other_db_events[-1].type == EventType.RUN_FINISHED
        finally:
            release.set()
            a_events = await asyncio.wait_for(task_a, timeout=5)
        assert a_events[-1].type == EventType.RUN_FINISHED


async def test_same_runtime_and_aliased_db_paths_conflict(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    real_dir = tmp_path / "real"
    (real_dir / "sub").mkdir(parents=True)
    db = real_dir / "sessions.db"
    dotted = real_dir / "sub" / ".." / "sessions.db"
    linked = tmp_path / "linked.db"
    linked.symlink_to(db)

    entered, release = asyncio.Event(), asyncio.Event()
    rt_a = LocalRuntime(
        _settings(ws, session_db=db), model=_gated_model(entered, release, reply="a")
    )
    rt_dotted = LocalRuntime(_settings(ws, session_db=dotted), model=_echo_model("dotted"))
    rt_linked = LocalRuntime(_settings(ws, session_db=linked), model=_echo_model("linked"))

    async with rt_a, rt_dotted, rt_linked:
        task_a = asyncio.create_task(_drain_turn(rt_a, "shared", "hold"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            await _expect_conflict(rt_a, "shared")
            await _expect_conflict(rt_dotted, "shared")
            await _expect_conflict(rt_linked, "shared")
        finally:
            release.set()
            a_events = await asyncio.wait_for(task_a, timeout=5)
        assert a_events[-1].type == EventType.RUN_FINISHED


class _UnhashableStore(InMemoryStepStore):
    __hash__: ClassVar[None] = None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _UnhashableStore)


async def _assert_pair_conflicts(
    tmp_path: Path, store_a: StepStore, store_b: StepStore, *, should_conflict: bool
) -> None:
    ws = tmp_path / "ws"
    entered, release = asyncio.Event(), asyncio.Event()
    rt_a = LocalRuntime(
        _settings(ws),
        model=_gated_model(entered, release, reply="a"),
        step_store=store_a,
    )
    rt_b = LocalRuntime(_settings(ws), model=_echo_model("b"), step_store=store_b)
    async with rt_a, rt_b:
        task_a = asyncio.create_task(_drain_turn(rt_a, "shared", "hold"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            if should_conflict:
                await _expect_conflict(rt_b, "shared")
            else:
                b_events = await _drain_turn(rt_b, "shared", "free")
                assert b_events[-1].type == EventType.RUN_FINISHED
        finally:
            release.set()
            a_events = await asyncio.wait_for(task_a, timeout=5)
        assert a_events[-1].type == EventType.RUN_FINISHED


async def test_explicit_step_store_identity_and_unhashable_store(tmp_path: Path) -> None:
    shared_mem = InMemoryStepStore()
    await _assert_pair_conflicts(tmp_path, shared_mem, shared_mem, should_conflict=True)
    await _assert_pair_conflicts(
        tmp_path, InMemoryStepStore(), InMemoryStepStore(), should_conflict=False
    )

    shared_sql = SqliteStepStore(database=tmp_path / "explicit.db")
    await _assert_pair_conflicts(tmp_path, shared_sql, shared_sql, should_conflict=True)

    unhashable_a, unhashable_b = _UnhashableStore(), _UnhashableStore()
    with pytest.raises(TypeError):
        hash(unhashable_a)
    assert unhashable_a == unhashable_b
    await _assert_pair_conflicts(tmp_path, unhashable_a, unhashable_a, should_conflict=True)
    await _assert_pair_conflicts(tmp_path, unhashable_a, unhashable_b, should_conflict=False)


async def test_cross_os_thread_event_loop_sees_active_claim(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    db = tmp_path / "threaded.db"
    entered, release = asyncio.Event(), asyncio.Event()
    worker_calls = 0

    async def _worker_stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        nonlocal worker_calls
        worker_calls += 1
        yield "worker"

    async def _run_in_other_loop() -> str:
        rt_worker = LocalRuntime(
            _settings(ws, session_db=db),
            model=FunctionModel(stream_function=_worker_stream),
        )
        async with rt_worker:
            try:
                events = await _drain_turn(rt_worker, "shared", "from-thread")
            except ConcurrentRunError as exc:
                return f"conflict:{exc}"
            return f"ok:{events[-1].type}"

    rt_main = LocalRuntime(
        _settings(ws, session_db=db),
        model=_gated_model(entered, release, reply="main"),
    )
    async with rt_main:
        task_main = asyncio.create_task(_drain_turn(rt_main, "shared", "hold"))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            outcome = await asyncio.wait_for(
                asyncio.to_thread(asyncio.run, _run_in_other_loop()), timeout=5
            )
            assert outcome.startswith("conflict:")
            assert worker_calls == 0
        finally:
            release.set()
            main_events = await asyncio.wait_for(task_main, timeout=5)
        assert main_events[-1].type == EventType.RUN_FINISHED

    after = await asyncio.wait_for(asyncio.to_thread(asyncio.run, _run_in_other_loop()), timeout=5)
    assert after == f"ok:{EventType.RUN_FINISHED}"
    assert worker_calls == 1
