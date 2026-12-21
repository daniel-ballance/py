"""Tests for read-only interrupted-turn reconciliation, bounds, and fail-closed recovery."""

import os
import socket
import sqlite3
from datetime import UTC, datetime

import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    StepEvent,
    ToolEffectRecord,
    is_provider_valid,
)
from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.core.agent.ownership import (
    OWNER_HOST_KEY,
    OWNER_PID_KEY,
    ParentSteps,
    TurnOwnership,
    is_active_run,
    owner_state,
    register_active_run,
    release_active_run,
)
from py_agent.core.session import recovery as recovery_mod
from py_agent.core.session.recovery import RECOVERY_RUN_ID_KEY, resolve_thread_history
from py_agent.core.session.recovery_effects import (
    CODE_MODE_CAVEAT,
    MAX_NESTED_EFFECTS,
    MAX_RECOVERED_CALLS,
    lookup_effect,
    sanitize_failure_detail,
)
from py_agent.core.session.store import fork_thread_history, load_thread_history
from py_agent.protocol import RECOVERY_METADATA_KEY


def _always_dead(_pid: int, *, since: datetime) -> bool:
    _ = _pid, since
    return False


def _dead_owner_meta() -> dict[str, str]:
    return {OWNER_PID_KEY: "999999", OWNER_HOST_KEY: socket.gethostname()}


async def _add_abandoned_run(
    store: InMemoryStepStore,
    run_id: str,
    thread_id: str,
    *,
    messages: list[ModelMessage] | None = None,
    state: str = "interrupted",
) -> RunRecord:
    record = RunRecord(
        run_id=run_id,
        conversation_id=thread_id,
        agent_name="py",
        metadata=_dead_owner_meta(),
    )
    await store.register_run(record)
    await store.append_event(
        StepEvent(run_id=run_id, kind="run_started", step_index=0, timestamp=datetime.now(UTC))
    )
    if messages is not None:
        await store.save_snapshot(
            ContinuableSnapshot(
                run_id=run_id,
                step_index=1,
                state="interrupted" if state == "interrupted" else "complete",
                messages=messages,
                conversation_id=thread_id,
                agent_name="py",
            )
        )
    return record


async def _seed_effect(
    store: InMemoryStepStore,
    run_id: str,
    call: tuple[str, str],
    *,
    status: str = "started",
    summary: str | None = None,
) -> None:
    call_id, tool_name = call
    now = datetime.now(UTC)
    await store.record_tool_effect(
        ToolEffectRecord(
            tool_call_id=call_id,
            tool_name=tool_name,
            run_id=run_id,
            status="completed"
            if status == "completed"
            else ("failed" if status == "failed" else "started"),
            started_at=now,
            ended_at=None if status == "started" else now,
            effect_summary=summary,
        )
    )


async def _seed_code_mode_nested(store: InMemoryStepStore, run_id: str) -> None:
    now = datetime.now(UTC)
    for ordinal in range(1, MAX_NESTED_EFFECTS + 3):
        nested_id = f"c-code__{ordinal}"
        status = "completed" if ordinal == 1 else ("failed" if ordinal == 2 else "started")
        await store.append_event(
            StepEvent(
                run_id=run_id,
                kind="tool_call_started",
                step_index=1,
                timestamp=now,
                tool_call_id=nested_id,
                tool_name="write_file",
            )
        )
        await _seed_effect(store, run_id, (nested_id, "write_file"), status=status)
    await store.append_event(
        StepEvent(
            run_id=run_id,
            kind="tool_call_started",
            step_index=1,
            timestamp=now,
            tool_call_id="c-code__spec_1",
            tool_name="write_file",
        )
    )


@pytest.mark.integration
async def test_reconcile_interrupted_outcomes_and_code_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()
    run_id = "abandoned-1"
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("do work")]),
        ModelResponse(
            parts=[
                ToolCallPart("read_file", {"path": "keep.py"}, tool_call_id="c-sibling"),
                ToolCallPart("read_file", {"path": "a.py"}, tool_call_id="c-done"),
                ToolCallPart("write_file", {"path": "b.py"}, tool_call_id="c-fail"),
                ToolCallPart(
                    "secret_tool",
                    {"token": "top-secret"},
                    tool_call_id="c-priv-fail",
                    ui_visibility="private",
                ),
                ToolCallPart("shell", {"command": "ls"}, tool_call_id="c-started"),
                ToolCallPart("grep", {"pattern": "x"}, tool_call_id="c-missing"),
                ToolCallPart("run_code", {"code": "pass"}, tool_call_id="c-code"),
                ToolCallPart("run_code", {"code": "1 + 1"}, tool_call_id="c-code-bare"),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    "read_file",
                    "original sibling output",
                    "c-sibling",
                    metadata={"custom": "kept"},
                )
            ],
            state="interrupted",
        ),
    ]
    await _add_abandoned_run(store, run_id, "t", messages=messages)
    await _seed_effect(store, run_id, ("c-done", "read_file"), status="completed")
    await _seed_effect(
        store, run_id, ("c-fail", "write_file"), status="failed", summary="PermissionError: /secret"
    )
    await _seed_effect(
        store,
        run_id,
        ("c-priv-fail", "secret_tool"),
        status="failed",
        summary="RuntimeError: leaked-secret-value",
    )
    await _seed_effect(store, run_id, ("c-started", "shell"), status="started")
    await _seed_effect(store, run_id, ("c-code", "run_code"), status="started")
    await _seed_effect(store, run_id, ("c-code-bare", "run_code"), status="completed")
    await _seed_code_mode_nested(store, run_id)

    resolved = await resolve_thread_history(store, "t")
    assert resolved is not None
    resolved_run_id, resolved_messages = resolved
    assert resolved_run_id == run_id
    assert is_provider_valid(resolved_messages)
    returns = {
        part.tool_call_id: part
        for msg in resolved_messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    }

    assert returns["c-sibling"].outcome == "success"
    assert returns["c-sibling"].content == "original sibling output"
    assert returns["c-sibling"].metadata == {"custom": "kept"}
    assert returns["c-done"].outcome == "interrupted"
    assert returns["c-done"].metadata == {
        SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True,
        RECOVERY_METADATA_KEY: "completed_unavailable",
    }
    assert returns["c-fail"].outcome == "failed"
    assert "PermissionError" in str(returns["c-fail"].content)
    assert "/secret" not in str(returns["c-fail"].content)
    assert returns["c-priv-fail"].ui_visibility == "private"
    assert "RuntimeError" not in str(returns["c-priv-fail"].content)
    assert "leaked-secret-value" not in str(returns["c-priv-fail"].content)
    assert returns["c-started"].metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
    assert returns["c-missing"].metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}

    code_text = str(returns["c-code"].content)
    assert CODE_MODE_CAVEAT in code_text
    assert "step 1: completed (output unavailable)" in code_text
    assert "step 2: failed" in code_text
    assert "step 3: unknown" in code_text
    assert "2 additional nested step(s) omitted" in code_text
    assert "__spec_" not in code_text
    bare_code_text = str(returns["c-code-bare"].content)
    assert CODE_MODE_CAVEAT in bare_code_text
    assert "Recorded nested steps:" not in bare_code_text

    assert sanitize_failure_detail("ValueError('secret')", ui_visibility="public") == "ValueError"
    assert sanitize_failure_detail("not an error", ui_visibility=None) is None
    assert sanitize_failure_detail(None, ui_visibility=None) is None
    assert sanitize_failure_detail("ValueError: x", ui_visibility="redacted") is None


@pytest.mark.integration
async def test_reconcile_bounds_read_only_and_fork(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()
    total = MAX_RECOVERED_CALLS + 3
    calls = [
        ToolCallPart("read_file", {"path": f"f{i}.py"}, tool_call_id=f"c-{i}") for i in range(total)
    ]
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("many")]),
        ModelResponse(parts=[ToolCallPart("read_file", {"path": "ok.py"}, tool_call_id="settled")]),
        ModelRequest(parts=[ToolReturnPart("read_file", "kept", "settled")]),
        ModelResponse(parts=calls[:MAX_RECOVERED_CALLS]),
        ModelResponse(parts=calls[MAX_RECOVERED_CALLS:]),
    ]
    await _add_abandoned_run(store, "many-run", "t", messages=messages)

    runs_before = len(await store.list_runs(conversation_id="t"))
    first = await load_thread_history(store, "t")
    second = await load_thread_history(store, "t")
    assert len(await store.list_runs(conversation_id="t")) == runs_before
    assert first is not None
    assert second is not None
    assert is_provider_valid(first)
    assert len(first) == len(second)

    returns = [
        part
        for msg in first
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert returns[0].tool_call_id == "settled"
    assert returns[0].content == "kept"
    recovered = [p for p in returns if p.tool_call_id != "settled"]
    assert len(recovered) == MAX_RECOVERED_CALLS
    assert "3 additional interrupted tool call(s) omitted" in str(recovered[-1].content)

    async def _noop_init(target: str, msgs: list[ModelMessage]) -> None:
        _ = target, msgs

    forked = await fork_thread_history(store, "t", initialize=_noop_init)
    assert forked.parent_run_id == "many-run"
    forked_history = await load_thread_history(store, forked.thread_id)
    assert forked_history is not None
    assert is_provider_valid(forked_history)

    forked_explicit = await fork_thread_history(
        store, "t", run_id="many-run", initialize=_noop_init
    )
    assert forked_explicit.parent_run_id == "many-run"

    with pytest.raises(LookupError):
        await fork_thread_history(store, "t", run_id="nonexistent", initialize=_noop_init)
    with pytest.raises(LookupError):
        await fork_thread_history(store, "empty-thread", initialize=_noop_init)
    with pytest.raises(LookupError):
        await fork_thread_history(store, "empty-thread", run_id="missing", initialize=_noop_init)

    await store.register_run(
        RunRecord(run_id="rename-only", conversation_id="meta-only", metadata={"kind": "rename"})
    )
    with pytest.raises(LookupError):
        await fork_thread_history(store, "meta-only", run_id="rename-only", initialize=_noop_init)


@pytest.mark.integration
async def test_missing_checkpoint_and_unrepresented_activity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()
    now = datetime.now(UTC)
    await store.register_run(
        RunRecord(run_id="prev", conversation_id="t", agent_name="py", metadata=_dead_owner_meta())
    )
    await store.append_event(
        StepEvent(run_id="prev", kind="run_completed", step_index=0, timestamp=now)
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="prev",
            step_index=0,
            state="complete",
            messages=[
                ModelRequest(parts=[UserPromptPart("turn 1")]),
                ModelResponse(parts=[TextPart("done 1")]),
            ],
        )
    )
    await store.register_run(
        RunRecord(run_id="ren", conversation_id="t", agent_name="py", metadata={"kind": "rename"})
    )
    await _add_abandoned_run(store, "crashed-no-snap", "t", messages=None)
    for cid, name in (
        ("rc-1", "run_code"),
        ("rc-1__1", "write_file"),
        ("rc-1__spec_1", "write_file"),
    ):
        await store.append_event(
            StepEvent(
                run_id="crashed-no-snap",
                kind="tool_call_started",
                step_index=0,
                timestamp=now,
                tool_call_id=cid,
                tool_name=name,
            )
        )
    for idx in range(MAX_RECOVERED_CALLS + 2):
        await _seed_effect(store, "crashed-no-snap", (f"extra-{idx}", "shell"), status="started")

    resolved = await resolve_thread_history(store, "t")
    assert resolved is not None
    rec_run_id, rec_messages = resolved
    assert rec_run_id == "crashed-no-snap"
    assert isinstance(rec_messages[-1], ModelResponse)
    assert rec_messages[-1].metadata == {
        RECOVERY_RUN_ID_KEY: "crashed-no-snap",
        RECOVERY_METADATA_KEY: "missing_checkpoint",
    }
    assert isinstance(rec_messages[-1].parts[0], TextPart)
    note_text = rec_messages[-1].parts[0].content
    assert "was interrupted before a result was saved" in note_text
    assert CODE_MODE_CAVEAT in note_text
    assert "additional recorded tool call(s) omitted" in note_text
    assert "rc-1__1" not in note_text

    complete_run = "complete-with-unrep"
    await _add_abandoned_run(
        store,
        complete_run,
        "t2",
        state="complete",
        messages=[
            ModelRequest(parts=[UserPromptPart("go")]),
            ModelResponse(parts=[ToolCallPart("run_code", {"code": "x"}, tool_call_id="rep-1")]),
            ModelRequest(parts=[ToolReturnPart("run_code", "ok", "rep-1")]),
        ],
    )
    await store.append_event(
        StepEvent(
            run_id=complete_run,
            kind="tool_call_started",
            step_index=1,
            timestamp=now,
            tool_call_id="rep-1__1",
            tool_name="read_file",
        )
    )
    settled = await resolve_thread_history(store, "t2")
    assert settled is not None
    assert not any(
        isinstance(m, ModelResponse) and (m.metadata or {}).get(RECOVERY_METADATA_KEY)
        for m in settled[1]
    )

    await store.append_event(
        StepEvent(
            run_id=complete_run,
            kind="tool_call_started",
            step_index=2,
            timestamp=now,
            tool_call_id="unrep-2",
            tool_name="write_file",
        )
    )
    with_note = await resolve_thread_history(store, "t2")
    assert with_note is not None
    assert with_note[1][-1].metadata == {
        RECOVERY_RUN_ID_KEY: complete_run,
        RECOVERY_METADATA_KEY: "missing_checkpoint",
    }

    await _add_abandoned_run(store, "empty-crash", "t3", messages=None)
    assert await resolve_thread_history(store, "t3") is None


class _BrokenStore(InMemoryStepStore):
    async def list_events(self, *, run_id: str) -> list[StepEvent]:
        _ = run_id
        msg = "events corrupt"
        raise sqlite3.OperationalError(msg)

    async def list_unresolved_tool_effects(self, *, run_id: str) -> list[ToolEffectRecord]:
        _ = run_id
        msg = "effects corrupt"
        raise sqlite3.OperationalError(msg)

    async def latest_snapshot(
        self, *, run_id: str, include_interrupted: bool = False
    ) -> ContinuableSnapshot | None:
        _ = run_id, include_interrupted
        msg = "snapshot corrupt"
        raise sqlite3.OperationalError(msg)

    async def get_tool_effect(self, *, run_id: str, tool_call_id: str) -> ToolEffectRecord | None:
        _ = run_id, tool_call_id
        msg = "effect read failed"
        raise sqlite3.OperationalError(msg)


@pytest.mark.integration
async def test_storage_errors_scope_validation_legacy_and_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    broken = _BrokenStore()
    await broken.register_run(
        RunRecord(run_id="bad-1", conversation_id="t", agent_name="py", metadata=_dead_owner_meta())
    )
    recovered = await resolve_thread_history(broken, "t")
    assert recovered is not None
    assert isinstance(recovered[1][-1], ModelResponse)
    assert isinstance(recovered[1][-1].parts[0], TextPart)
    text = recovered[1][-1].parts[0].content
    assert "could not be read" in text
    assert "could not be fully verified" in text
    assert await lookup_effect(broken, "bad-1", "c1") is None

    class _WrongRunStore(InMemoryStepStore):
        async def get_tool_effect(
            self, *, run_id: str, tool_call_id: str
        ) -> ToolEffectRecord | None:
            _ = run_id
            return ToolEffectRecord(
                tool_call_id=tool_call_id,
                tool_name="wrong_tool",
                run_id="other-run",
                status="completed",
                started_at=datetime.now(UTC),
            )

    class _WrongNameStore(InMemoryStepStore):
        async def get_tool_effect(
            self, *, run_id: str, tool_call_id: str
        ) -> ToolEffectRecord | None:
            return ToolEffectRecord(
                tool_call_id=tool_call_id,
                tool_name="wrong_tool",
                run_id=run_id,
                status="completed",
                started_at=datetime.now(UTC),
            )

    assert await lookup_effect(_WrongRunStore(), "r1", "c1") is None
    assert await lookup_effect(_WrongNameStore(), "r1", "c1", expected_tool_name="ok") is None

    legacy = InMemoryStepStore()
    await legacy.register_run(RunRecord(run_id="leg-ok", conversation_id="leg-settled"))
    await legacy.save_snapshot(
        ContinuableSnapshot(
            run_id="leg-ok",
            step_index=0,
            state="complete",
            messages=[
                ModelRequest(parts=[UserPromptPart("legacy ok")]),
                ModelResponse(parts=[TextPart("legacy reply")]),
            ],
        )
    )
    leg_settled = await resolve_thread_history(legacy, "leg-settled")
    assert leg_settled is not None
    assert not any(
        isinstance(m, ModelResponse) and (m.metadata or {}).get(RECOVERY_METADATA_KEY)
        for m in leg_settled[1]
    )

    await legacy.register_run(RunRecord(run_id="leg-fail", conversation_id="leg", agent_name="py"))
    await legacy.append_event(
        StepEvent(run_id="leg-fail", kind="run_failed", step_index=0, timestamp=datetime.now(UTC))
    )
    await legacy.save_snapshot(
        ContinuableSnapshot(
            run_id="leg-fail",
            step_index=0,
            state="interrupted",
            messages=[
                ModelRequest(parts=[UserPromptPart("old")]),
                ModelResponse(parts=[ToolCallPart("shell", {"command": "ls"}, tool_call_id="l1")]),
            ],
        )
    )
    leg_hist = await resolve_thread_history(legacy, "leg")
    assert leg_hist is not None
    assert any(
        isinstance(m, ModelResponse) and (m.metadata or {}).get(RECOVERY_RUN_ID_KEY) == "leg-fail"
        for m in leg_hist[1]
    )

    await legacy.register_run(RunRecord(run_id="unconf-f", conversation_id="unconf-frontier"))
    await legacy.save_snapshot(
        ContinuableSnapshot(
            run_id="unconf-f",
            step_index=0,
            state="interrupted",
            messages=[
                ModelRequest(parts=[UserPromptPart("maybe")]),
                ModelResponse(parts=[ToolCallPart("run_code", {"code": "1"}, tool_call_id="u-rc")]),
            ],
        )
    )
    unconf_hist = await resolve_thread_history(legacy, "unconf-frontier")
    assert unconf_hist is not None
    assert any(
        isinstance(part, ToolReturnPart)
        and "may still be running" in str(part.content)
        and CODE_MODE_CAVEAT in str(part.content)
        for msg in unconf_hist[1]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
    )

    await _assert_ownership_helpers(monkeypatch)


async def _assert_ownership_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    owners = TurnOwnership()
    assert owners.attach("not-open", "r1") is False
    assert owners.attach(None, "r1") is False
    register_active_run("active-run-probe")
    try:
        active_rec = RunRecord(run_id="active-run-probe", conversation_id="t", agent_name="py")
        assert await owner_state(active_rec) == "active"
    finally:
        release_active_run("active-run-probe")

    store = InMemoryStepStore()
    steps = ParentSteps(store=store, agent_name="py", delegation=True)
    agent = Agent(TestModel(custom_output_text="hi"), capabilities=[steps])
    await agent.run("hello", conversation_id="standalone")
    (standalone_run,) = await store.list_runs(conversation_id="standalone")
    assert not is_active_run(standalone_run.run_id)
    assert standalone_run.metadata[OWNER_PID_KEY] == str(os.getpid())

    monkeypatch.setattr(DelegationTasks, "child_id", staticmethod(lambda: "child-1"))
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), messages=[], run_id="r")
    child_cap = await steps.for_run(ctx)
    assert not isinstance(child_cap, ParentSteps)
