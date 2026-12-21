"""Unit and integration tests for abandoned-run recovery, dedupe, fork, and UI/bridge."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal

import pytest
from ag_ui.core import AssistantMessage
from pydantic_ai.messages import (
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryInfo,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    StepEvent,
    ToolEffectRecord,
    is_provider_valid,
)

from py_agent.config import PySettings
from py_agent.core.agent.context import COMPACTED_TOOL_PLACEHOLDER
from py_agent.core.session import LocalRuntime
from py_agent.core.session import recovery as recovery_mod
from py_agent.core.session.recovery import resolve_thread_history
from py_agent.core.session.store import (
    compact_thread_history,
    fork_thread_history,
    load_thread_history,
    rename_thread,
)
from py_agent.protocol import RunRequest

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_T0 = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
_DEAD_PID = "999999"


def _always_dead(_pid: int, *, since: datetime) -> bool:
    return False


def _always_alive(_pid: int, *, since: datetime) -> bool:
    return True


def _req(text: str, ts: datetime = _T0) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text, timestamp=ts)], timestamp=ts)


def _resp(text: str, ts: datetime = _T0) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)], timestamp=ts)


def _texts(msgs: list[ModelMessage]) -> list[str]:
    resps = [m for m in msgs if isinstance(m, ModelResponse)]
    return [p.content for m in resps for p in m.parts if isinstance(p, TextPart)]


def _returns(msgs: list[ModelMessage]) -> list[ToolReturnPart]:
    reqs = [m for m in msgs if isinstance(m, ModelRequest)]
    return [p for m in reqs for p in m.parts if isinstance(p, ToolReturnPart)]


async def _reg(
    s: InMemoryStepStore, th: str, r: str, meta: dict[str, str] | None = None, ts: datetime = _T0
) -> None:
    await s.register_run(
        RunRecord(run_id=r, conversation_id=th, agent_name="py", metadata=meta or {}, started_at=ts)
    )


async def _snap(
    s: InMemoryStepStore,
    th: str,
    r: str,
    msgs: list[ModelMessage],
    state: Literal["complete", "interrupted"] = "complete",
) -> None:
    snap = ContinuableSnapshot(
        run_id=r, step_index=0, messages=msgs, conversation_id=th, timestamp=_T0, state=state
    )
    await s.save_snapshot(snap)


async def _eff(s: InMemoryStepStore, r: str, cid: str, tool: str, ts: datetime = _T0) -> None:
    await s.record_tool_effect(
        ToolEffectRecord(
            tool_call_id=cid, tool_name=tool, run_id=r, status="started", started_at=ts
        )
    )


async def _add_complete(
    s: InMemoryStepStore, th: str, r: str, msgs: list[ModelMessage], ts: datetime = _T0
) -> None:
    await _reg(s, th, r, ts=ts)
    await _snap(s, th, r, msgs)
    await s.append_event(
        StepEvent(run_id=r, kind="run_completed", step_index=0, timestamp=ts, conversation_id=th)
    )


async def test_in_process_live_writer_protected_until_completion(tmp_path: Path) -> None:
    settings = PySettings(
        workspace=tmp_path, session_db=tmp_path / ".py" / "sessions.db", no_plugins=True
    )
    entered, release, calls = asyncio.Event(), asyncio.Event(), 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal calls
        _ = info
        calls += 1
        if calls == 1:
            code = "await write_file(path='a.txt', content='hi')"
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
            return
        entered.set()
        await release.wait()
        yield f"done ({len(messages)})"

    async with (
        LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn)) as rt1,
        LocalRuntime(settings, model=TestModel()) as rt2,
    ):

        async def run_turn() -> None:
            async for _ in rt1.run_stream(RunRequest(thread_id="live", prompt="work")):
                pass

        task = asyncio.create_task(run_turn())
        async with asyncio.timeout(10):
            await entered.wait()
            for rt in (rt1, rt2):
                snap = await rt.load_messages_snapshot("live")
                assert not any(
                    "[Py recovery]" in (m.content or "")
                    for m in snap.messages
                    if isinstance(m, AssistantMessage)
                )
            release.set()
            await task

        final_history = await load_thread_history(rt2._step_store, "live")
        assert final_history is not None
        assert any("done (" in text for text in _texts(final_history))
        assert not any("[Py recovery]" in text for text in _texts(final_history))


async def test_prior_turns_and_anchor_only_snapshotless_abandoned_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()
    t1, t2, t3 = _T0, _T0 + timedelta(seconds=10), _T0 + timedelta(seconds=20)
    await _add_complete(store, "th", "r1", [_req("first", t1), _resp("answer 1", t1)], ts=t1)
    await _reg(store, "th", "r2", {"owner_pid": _DEAD_PID, "latest_prompt": "run step two"}, ts=t2)
    await _eff(store, "r2", "c2", "shell", ts=t2)
    await _eff(store, "r2", "c3", "write_file", ts=t3)

    resolved = await resolve_thread_history(store, "th")
    assert resolved is not None
    assert resolved[0] == "r2"
    assert is_provider_valid(resolved[1])
    notices = _texts(resolved[1])
    assert notices[0] == "answer 1"
    assert notices[1].startswith("[Py recovery] Previous tool calls (`shell`, `write_file`)")
    assert "unknown which nested calls" not in notices[1]
    assert "(saved prompt excerpt: run step two)" in notices[1]

    await _reg(store, "no-ex", "a1", {"owner_pid": _DEAD_PID}, ts=t1)
    await _eff(store, "a1", "c1", "shell", ts=t1)
    await _reg(store, "no-ex", "a2", {"owner_pid": _DEAD_PID, "latest_prompt": "retry"}, ts=t2)
    await _eff(store, "a2", "c2", "run_code", ts=t2)
    no_ex = await resolve_thread_history(store, "no-ex")
    assert no_ex is not None
    assert no_ex[0] == "a2"
    assert "[Interrupted turn — prompt not saved]" in str(no_ex[1][0])
    assert len(_texts(no_ex[1])) == 2
    assert "(saved prompt excerpt: retry)" in _texts(no_ex[1])[1]

    await _reg(store, "with-ex", "b1", {"owner_pid": _DEAD_PID, "preview": "fix build"}, ts=t1)
    await _eff(store, "b1", "cb", "shell", ts=t1)
    with_ex = await resolve_thread_history(store, "with-ex")
    assert with_ex is not None
    assert "[Interrupted turn — saved prompt excerpt: fix build]" in str(with_ex[1][0])


async def test_prompt_only_complete_snapshot_filter_and_special_kind() -> None:
    store = InMemoryStepStore()
    r1_req = ModelRequest(parts=[UserPromptPart(content="hello", timestamp=_T0)], run_id="run-1")
    r1_resp = ModelResponse(parts=[TextPart(content="world")], timestamp=_T0, run_id="run-1")
    await _add_complete(store, "th", "r1", [r1_req, r1_resp])
    r2b_req = ModelRequest(
        parts=[UserPromptPart(content="cancelled turn 2", timestamp=_T0)], run_id="run-2b"
    )
    cases: list[tuple[str, list[ModelMessage]]] = [
        ("r2", [_req("cancelled")]),
        ("r2b", [r1_req, r1_resp, r2b_req]),
        ("r2c", []),
    ]
    for rid, msgs in cases:
        await _reg(store, "th", rid)
        await _snap(store, "th", rid, msgs)
        await store.append_event(
            StepEvent(run_id=rid, kind="run_failed", step_index=0, conversation_id="th")
        )
    resolved = await resolve_thread_history(store, "th")
    assert resolved is not None
    assert resolved[0] == "r1"
    assert _texts(resolved[1]) == ["world"]

    retry_req = ModelRequest(
        parts=[
            RetryFeedbackPart(
                content="Please answer.", retry=RetryInfo(cause="no_output"), timestamp=_T0
            )
        ],
        run_id="run-retry",
    )
    await _reg(store, "th", "r-retry")
    await _snap(
        store,
        "th",
        "r-retry",
        [
            r1_req,
            r1_resp,
            ModelRequest(parts=[UserPromptPart(content="edit", timestamp=_T0)], run_id="run-retry"),
            ModelResponse(parts=[TextPart(content="did work")], timestamp=_T0, run_id="run-retry"),
            retry_req,
        ],
    )
    with_retry = await resolve_thread_history(store, "th")
    assert with_retry is not None
    assert with_retry[0] == "r-retry"
    assert _texts(with_retry[1]) == ["world", "did work"]

    await _reg(store, "th", "r3", {"kind": "manual_compaction"})
    await _snap(store, "th", "r3", [_req("compacted")])
    special = await resolve_thread_history(store, "th")
    assert special is not None
    assert special[0] == "r3"


async def test_interrupted_batch_preserves_sibling_return_and_reused_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()
    t1, t2 = _T0, _T0 + timedelta(seconds=30)
    old_ret = ToolReturnPart(
        "read_file", "earlier", "shared", metadata={"keep": "older"}, timestamp=t1
    )
    sib_ret = ToolReturnPart(
        "read_file", "sibling", "sib-1", metadata={"custom": True}, timestamp=t2, outcome="failed"
    )
    call1 = ModelResponse(parts=[ToolCallPart("read_file", {}, "shared")], timestamp=t1)
    call2 = ModelResponse(
        parts=[
            ToolCallPart("read_file", {"path": "a"}, "sib-1"),
            ToolCallPart("run_code", {"code": "x=1"}, "shared"),
        ],
        timestamp=t2,
    )
    frontier = [
        _req("t1", t1),
        call1,
        ModelRequest(parts=[old_ret], timestamp=t1),
        _resp("done 1", t1),
        _req("t2", t2),
        call2,
        ModelRequest(parts=[sib_ret], timestamp=t2),
    ]
    await _reg(store, "th", "r-batch", {"owner_pid": _DEAD_PID}, ts=t2)
    await _snap(store, "th", "r-batch", frontier, "interrupted")
    await _eff(store, "r-batch", "shared", "run_code", ts=t2)

    history = await load_thread_history(store, "th")
    assert history is not None
    assert is_provider_valid(history)
    rets = _returns(history)
    assert rets[:2] == [old_ret, sib_ret]
    assert rets[2].tool_call_id == "shared"
    assert rets[2].outcome == "interrupted"
    assert rets[2].metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
    assert "unknown which nested calls" in str(rets[2].content)


@pytest.mark.parametrize("terminal_kind", ["run_completed", "run_failed"])
async def test_terminal_event_with_residual_started_effect_is_not_abandoned(
    monkeypatch: pytest.MonkeyPatch,
    terminal_kind: Literal["run_completed", "run_failed"],
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()
    await _reg(store, "th", "r1", {"owner_pid": _DEAD_PID})
    await _snap(store, "th", "r1", [_req("hi"), _resp("settled")])
    await _eff(store, "r1", "c1", "shell")
    await store.append_event(
        StepEvent(run_id="r1", kind=terminal_kind, step_index=1, conversation_id="th")
    )

    history = await load_thread_history(store, "th")
    assert history is not None
    assert _texts(history) == ["settled"]


async def test_liveness_matrix_pids_probe_error_and_race_reread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryStepStore()
    for thread, meta in [
        ("same-pid", {"owner_pid": str(os.getpid())}),
        ("other-live", {"owner_pid": "424242"}),
        ("missing-pid", {}),
        ("alpha-pid", {"owner_pid": "abc"}),
        ("zero-pid", {"owner_pid": "0"}),
    ]:
        await _reg(store, thread, f"run-{thread}", meta)
        await _eff(store, f"run-{thread}", "c", "shell")
    assert await load_thread_history(store, "same-pid") is None
    monkeypatch.setattr(recovery_mod, "process_running", _always_alive)
    assert await load_thread_history(store, "other-live") is None

    def _fail_probe(_pid: int, *, since: datetime) -> bool:
        raise OSError

    monkeypatch.setattr(recovery_mod, "process_running", _fail_probe)
    assert await load_thread_history(store, "other-live") is None
    for bad_thread in ("missing-pid", "alpha-pid", "zero-pid"):
        unconfirmed = await load_thread_history(store, bad_thread)
        assert unconfirmed is not None
        assert "The earlier writer may still be running" in _texts(unconfirmed)[0]

    class RacingStore(InMemoryStepStore):
        event_reads = 0

        async def list_events(self, *, run_id: str) -> list[StepEvent]:
            self.event_reads += 1
            if self.event_reads == 2:
                ev = StepEvent(
                    run_id=run_id, kind="run_completed", step_index=1, conversation_id="race"
                )
                await self.append_event(ev)
            return await super().list_events(run_id=run_id)

    racing = RacingStore()
    await _reg(racing, "race", "r-race", {"owner_pid": _DEAD_PID})
    await _snap(racing, "race", "r-race", [_req("hi"), _resp("finished on time")])
    await _eff(racing, "r-race", "cr", "shell")
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    raced = await load_thread_history(racing, "race")
    assert raced is not None
    assert _texts(raced) == ["finished on time"]
    assert racing.event_reads == 2


async def test_unrepairable_frontier_same_run_complete_and_consecutive_abandoned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()
    t1, t2, t3 = _T0, _T0 + timedelta(seconds=10), _T0 + timedelta(seconds=20)
    await _add_complete(store, "bad-front", "r0", [_req("ok", t1), _resp("settled", t1)], ts=t1)
    malformed = [
        _req("dup", t2),
        ModelResponse(
            parts=[ToolCallPart("shell", {}, "dup"), ToolCallPart("shell", {}, "dup")], timestamp=t2
        ),
    ]
    await _reg(store, "bad-front", "r-bad", {"owner_pid": _DEAD_PID}, ts=t2)
    await _snap(store, "bad-front", "r-bad", malformed, "interrupted")
    fallback = await load_thread_history(store, "bad-front")
    assert fallback is not None
    assert is_provider_valid(fallback)
    assert _texts(fallback)[0] == "settled"
    assert _texts(fallback)[1].startswith("[Py recovery] A previous tool call was interrupted")

    await _reg(store, "same-run", "r-same", {"owner_pid": _DEAD_PID}, ts=t1)
    await _snap(store, "same-run", "r-same", [_req("s1", t1), _resp("s1 done", t1)])
    await _eff(store, "r-same", "c2", "shell", ts=t2)
    same_history = await load_thread_history(store, "same-run")
    assert same_history is not None
    assert _texts(same_history)[0] == "s1 done"
    assert "`shell`" in _texts(same_history)[1]

    for run_id, ts, eff_id, tool in [
        ("c1", t1, "e1", "shell"),
        ("c2", t2, "e2", "run_code"),
    ]:
        await _reg(store, "seq", run_id, {"owner_pid": _DEAD_PID}, ts=ts)
        await _eff(store, run_id, eff_id, tool, ts=ts)
    await _add_complete(store, "seq", "c3", [_req("fresh", t3), _resp("clean", t3)], ts=t3)
    after_success = await load_thread_history(store, "seq")
    assert after_success is not None
    assert _texts(after_success) == ["clean"]


async def test_fork_and_compaction_with_recovered_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()

    async def no_init(_thread: str, _msgs: list[ModelMessage]) -> None:
        return None

    with pytest.raises(LookupError, match="No persisted checkpoint"):
        await fork_thread_history(store, "empty", initialize=no_init)
    assert await resolve_thread_history(store, "empty", up_to_run_id="missing") is None

    await _add_complete(store, "th", "r1", [_req("hello"), _resp("hi")])
    await _reg(store, "th", "r-abandoned", {"owner_pid": _DEAD_PID})
    frontier = [
        _req("hello"),
        _resp("hi"),
        _req("run script"),
        ModelResponse(parts=[ToolCallPart("run_code", {"code": "1+1"}, "rc1")]),
    ]
    await _snap(store, "th", "r-abandoned", frontier, "interrupted")
    await _eff(store, "r-abandoned", "rc1", "run_code")
    await _reg(store, "th", "r-empty")
    await _snap(store, "th", "r-empty", [_req("prompt only")])
    await rename_thread(store, "th", "Named Thread")

    assert await resolve_thread_history(store, "th", up_to_run_id="nope") is None
    for rid in ("r-empty", "missing"):
        with pytest.raises(LookupError, match="No matching checkpoint"):
            await fork_thread_history(store, "th", run_id=rid, initialize=no_init)

    default_fork = await fork_thread_history(store, "th", initialize=no_init)
    assert default_fork.parent_run_id == "r-abandoned"
    explicit_fork = await fork_thread_history(store, "th", run_id="r1", initialize=no_init)
    assert explicit_fork.parent_run_id == "r1"

    summary = await compact_thread_history(
        store, default_fork.thread_id, model=TestModel(), keep_recent_messages=0
    )
    assert summary.cleared_tool_returns == 1
    compacted = await load_thread_history(store, default_fork.thread_id)
    assert compacted is not None
    assert _returns(compacted)[0].content == COMPACTED_TOOL_PLACEHOLDER
    assert any("[Py recovery]" in text for text in _texts(compacted))
