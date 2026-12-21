"""Saved session costs: a resume prices each settled run once ever, and never trusts stale rows."""

import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    SqliteStepStore,
    StepStore,
)

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime, costs
from py_agent.core.session.costs import SessionCosts
from py_agent.plugins.pricing import response_cost
from py_agent.protocol import RunRequest

_MODEL = "claude-opus-5-5"
_ASK = ModelRequest(parts=[UserPromptPart("go")])


class _Counting(SqliteStepStore):
    """Count the snapshots a refresh reads: each one is a whole history to decode."""

    reads = 0

    async def latest_snapshot(
        self, *, run_id: str, include_interrupted: bool = False
    ) -> ContinuableSnapshot | None:
        self.reads += 1
        return await super().latest_snapshot(run_id=run_id, include_interrupted=include_interrupted)


def _response(index: int) -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(f"reply {index}")],
        usage=RequestUsage(input_tokens=1_000 + 37 * index, output_tokens=100 + index),
        model_name=_MODEL,
        provider_name="anthropic",
        timestamp=datetime(2026, 12, 1, 12, index, tzinfo=UTC),
        provider_response_id=f"resp-{index}",
    )


async def _save(
    store: StepStore,
    run_id: str,
    messages: list[ModelMessage],
    state: Literal["complete", "interrupted"] = "complete",
) -> None:
    await store.register_run(RunRecord(run_id=run_id, conversation_id="t", agent_name="py"))
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            step_index=0,
            messages=messages,
            conversation_id="t",
            agent_name="py",
            state=state,
        )
    )


async def _thread(store: StepStore, turns: int) -> list[ModelMessage]:
    history: list[ModelMessage] = []
    for index in range(turns):
        history = [*history, _ASK, _response(index)]
        await _save(store, f"r{index}", history)
    return history


def _rows(database: Path, table: str) -> int:
    with closing(sqlite3.connect(database)) as db:
        return int(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])  # noqa: S608


async def _owner(database: Path, store: StepStore) -> float:
    """Refresh as the runtime does when its own turn on the thread has just ended."""
    return await SessionCosts(database).refresh(store, "t", turn_ended=True)


async def test_resume_prices_each_settled_run_once_ever(tmp_path: Path) -> None:
    database = tmp_path / "sessions.db"
    store = _Counting(database=database)
    history = await _thread(store, 12)
    spent = await _owner(database, store)
    assert spent == await SessionCosts().refresh(store, "t") > 0
    assert store.reads == 24, "the first process and the unsaved scan read each run once"

    resumed = SessionCosts(database)
    assert await resumed.refresh(store, "t") == spent
    assert store.reads == 24, "a resume reread a run whose cost was already saved"

    await _save(store, "r12", [*history, _ASK, _response(12)])
    assert await resumed.refresh(store, "t", turn_ended=True) == await _owner(database, store)
    assert store.reads == 25, "the new run is read once, by the process that ran it"
    assert await SessionCosts(database).refresh(store, "t") == await SessionCosts().refresh(
        store, "t"
    )
    assert store.reads == 25 + 13


async def test_a_reader_saves_nothing_and_keeps_the_newest_run_open(tmp_path: Path) -> None:
    database = tmp_path / "sessions.db"
    store = _Counting(database=database)
    await _save(store, "r0", [_ASK, _response(0)])
    await _save(store, "r1", [_ASK, _response(0), _ASK, _response(1)])
    reader = SessionCosts(database)
    seen = await reader.refresh(store, "t")
    assert seen == response_cost(_response(0)) + response_cost(_response(1))
    with closing(sqlite3.connect(database)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema")}
    assert "py_session_costs" not in tables, "a reader saved costs for a run it does not own"

    grown = [_ASK, _response(0), _ASK, _response(1), _ASK, _response(2)]
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="r1", step_index=1, messages=grown, conversation_id="t", agent_name="py"
        )
    )
    assert await reader.refresh(store, "t") == seen + response_cost(_response(2)), (
        "a step snapshot is `complete` while its run goes on: the run was settled too early"
    )
    assert store.reads == 3, "the older run is read once, the newest on every refresh"
    assert await _owner(database, store) == await reader.refresh(store, "t")
    assert _rows(database, "py_session_cost_runs") == 2


async def test_unsettled_runs_are_reread_until_they_complete(tmp_path: Path) -> None:
    database = tmp_path / "sessions.db"
    store = _Counting(database=database)
    await _save(store, "r0", [_ASK, _response(0)], state="interrupted")
    first = await _owner(database, store)
    assert first == response_cost(_response(0)), "an interrupted run still cost its responses"
    assert _rows(database, "py_session_cost_runs") == 0

    resumed = SessionCosts(database)
    assert await resumed.refresh(store, "t") == first, "a saved response was charged twice"
    assert store.reads == 2
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="r0",
            step_index=1,
            messages=[_ASK, _response(0), _ASK, _response(1)],
            conversation_id="t",
            agent_name="py",
            state="complete",
        )
    )
    spent = await resumed.refresh(store, "t", turn_ended=True)
    assert spent == first + response_cost(_response(1))
    assert _rows(database, "py_session_cost_runs") == 1
    await resumed.refresh(store, "t", turn_ended=True)
    assert store.reads == 3


async def test_a_failed_save_is_retried_at_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "sessions.db"
    store = _Counting(database=database)
    history = await _thread(store, 2)
    live = SessionCosts(database)

    def locked(*_args: object) -> None:
        msg = "database is locked"
        raise sqlite3.OperationalError(msg)

    with monkeypatch.context() as patched:
        patched.setattr(costs._Ledger, "_save", locked)
        spent = await live.refresh(store, "t", turn_ended=True)
    assert spent == await SessionCosts().refresh(store, "t")
    await _save(store, "r2", [*history, _ASK, _response(2)])
    await live.refresh(store, "t", turn_ended=True)
    assert _rows(database, "py_session_cost_runs") == 3
    assert _rows(database, "py_session_costs") == 3


async def test_new_prices_reprice_a_thread_and_a_deleted_thread_keeps_no_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "sessions.db"
    store = _Counting(database=database)
    await _thread(store, 3)
    saved = SessionCosts(database)
    spent = await saved.refresh(store, "t", turn_ended=True)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE py_session_costs SET cost = cost + 1")
    assert await SessionCosts(database).refresh(store, "t") == pytest.approx(spent + 3)

    monkeypatch.setattr(costs, "pricing_version", lambda: "next")
    assert await _owner(database, store) == spent, "costs saved under old prices were kept"
    assert _rows(database, "py_session_costs") == 6

    await saved.discard("t")
    assert saved.get("t") is None
    assert _rows(database, "py_session_costs") == _rows(database, "py_session_cost_runs") == 0
    assert await SessionCosts(database).refresh(store, "t") == spent


async def test_an_unusable_ledger_never_changes_a_total_or_creates_a_database(
    tmp_path: Path,
) -> None:
    store = InMemoryStepStore()
    await _thread(store, 4)
    expected = await SessionCosts().refresh(store, "t")
    missing = tmp_path / "absent" / "sessions.db"
    detached = SessionCosts(missing)
    assert await detached.refresh(store, "t", turn_ended=True) == expected
    await detached.discard("t")
    assert not missing.parent.exists()

    garbage = tmp_path / "sessions.db"
    garbage.write_bytes(b"not a database" * 64)
    assert await SessionCosts(garbage).refresh(store, "t", turn_ended=True) == expected
    assert await SessionCosts(garbage).refresh(InMemoryStepStore(), "none") == 0.0


async def _rescanned(settings: PySettings) -> float:
    store = SqliteStepStore(database=settings.resolved_session_db)
    return await SessionCosts().refresh(store, "t")


async def test_runtime_saves_costs_with_the_session_and_drops_them_on_delete(
    tmp_path: Path,
) -> None:
    async def stream(messages, info) -> AsyncIterator[str]:
        yield "priced reply"

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    model = FunctionModel(stream_function=stream, model_name=_MODEL)
    database = settings.resolved_session_db
    async with LocalRuntime(settings, model=model) as runtime:
        assert not database.exists(), "starting a runtime created the session database"
        for prompt in ("one", "two"):
            async for _ in runtime.run_stream(RunRequest(thread_id="t", prompt=prompt)):
                pass
        spent = runtime.session_info("t").session_cost_usd
        assert spent is not None
        assert spent == await _rescanned(settings)
        assert _rows(database, "py_session_cost_runs") == 2
    async with LocalRuntime(settings, model=model) as resumed:
        await resumed.load_messages_snapshot("t")
        assert resumed.session_info("t").session_cost_usd == spent
        async for _ in resumed.run_stream(RunRequest(thread_id="t", prompt="three")):
            pass
        later = await _rescanned(settings)
        assert resumed.session_info("t").session_cost_usd == later
        assert later > spent
    async with LocalRuntime(settings, model=model) as last:
        await last.load_messages_snapshot("t")
        assert last.session_info("t").session_cost_usd == await _rescanned(settings)
        assert await last.catalog.delete_session("t")
        assert _rows(database, "py_session_costs") == 0


async def test_a_snapshot_loaded_mid_turn_never_settles_the_running_turn(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    seen_mid_turn: list[float | None] = []

    async def stream(messages, info) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args='{"code": "1 + 1"}')}
            return
        await runtime.load_messages_snapshot("t")
        seen_mid_turn.append(runtime.session_info("t").session_cost_usd)
        yield "done"

    model = FunctionModel(stream_function=stream, model_name=_MODEL)
    async with LocalRuntime(settings, model=model) as runtime:
        async for _ in runtime.run_stream(RunRequest(thread_id="t", prompt="go")):
            pass
        assert seen_mid_turn == [None], "a turn in flight has no settled cost to report yet"
        spent = runtime.session_info("t").session_cost_usd
        assert spent == await _rescanned(settings)
        assert spent is not None
        assert spent > 0
