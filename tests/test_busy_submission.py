"""Unit and stub-runtime tests for submission admission, busy guards, history, and turns."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self, cast

from ag_ui.core import BaseEvent, MessagesSnapshotEvent, RunFinishedEvent, RunStartedEvent

from py_agent.config import PySettings
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.modals.busy_modal import BusySessionModal
from py_agent.interfaces.tui.session.busy import (
    NO_CHECKPOINT_NOTICE,
    fork_busy_checkpoint,
    resolve_busy_checkpoint,
    restore_pending_submission,
)
from py_agent.interfaces.tui.session.selection import stage_once
from py_agent.interfaces.tui.transcript.turn import settle_unfinished_tool_cards
from py_agent.interfaces.tui.transcript.widgets import (
    Composer,
    SystemNoticeCard,
    ToolCallCard,
    UserMessageCard,
)
from py_agent.protocol import (
    AgentRuntime,
    CompactionSummary,
    ConcurrentRunError,
    ForkResult,
    ModelCatalogEntry,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
    switch_session,
)


def _settings(workspace: Path, *, session_db: Path) -> PySettings:
    return PySettings(
        workspace=workspace,
        session_db=session_db,
        enabled_plugins=("plan", "recall"),
        reasoning_effort=False,
    )


def _notices(app: PyApp) -> list[str]:
    return [str(card.render()) for card in app.query(SystemNoticeCard)]


def _user_prompts(app: PyApp) -> list[str]:
    return [card.prompt for card in app.query(UserMessageCard)]


async def _wait_for(predicate, pilot, *, attempts: int = 80) -> None:
    for _ in range(attempts):
        await pilot.pause(0.02)
        if predicate():
            return
    msg = "Timed out waiting for condition"
    raise AssertionError(msg)


async def _submit_composer(app: PyApp, pilot, text: str) -> None:
    composer = app.query_one("#composer", Composer)
    composer.focus()
    composer.load_text(text)
    await pilot.press("enter")


class _StubCatalog:
    async def list_models(self) -> list[ModelCatalogEntry]:
        return []

    async def list_workspace_paths(self) -> list[str]:
        return []

    async def reload(self) -> ReloadSummary:
        return ReloadSummary(model="test", skills_count=0, agents_count=0, models_count=0)

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        return SessionSummary(thread_id=thread_id, label=label, run_count=0)

    async def delete_session(self, _thread_id: str) -> bool:
        return False


@dataclass
class _StubSpec:
    sessions: list[SessionSummary] = field(default_factory=list)
    stream_events: list[BaseEvent] = field(default_factory=list)
    raise_on_first: Exception | None = None
    raise_after_first: Exception | None = None
    gate: asyncio.Event | None = None
    fork_error: Exception | None = None
    list_error: Exception | None = None
    compact_result: CompactionSummary | Exception | None = None
    busy_threads: set[str] = field(default_factory=set)


class _StubRuntime:
    def __init__(self, spec: _StubSpec | None = None) -> None:
        self.spec = spec if spec is not None else _StubSpec()
        self.catalog = _StubCatalog()
        self.started, self.closed_streams = asyncio.Event(), 0
        self.steered: list[str] = []
        self.requests: list[RunRequest] = []
        self.compact_calls: list[tuple[str, str | None, str | None, bool | None]] = []
        self.fork_calls: list[tuple[str, str | None]] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb, /) -> None:
        return None

    def session_info(self, thread_id: str) -> SessionInfo:
        return SessionInfo(
            thread_id=thread_id, model="test:stub", workspace="stub-workspace", skills_count=0
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        self.requests.append(request)
        try:
            self.started.set()
            if self.spec.gate is not None:
                await self.spec.gate.wait()
            if request.thread_id in self.spec.busy_threads:
                busy_msg = "busy"
                raise ConcurrentRunError(busy_msg)
            if self.spec.raise_on_first is not None:
                raise self.spec.raise_on_first
            if self.spec.stream_events:
                yield self.spec.stream_events[0]
            if self.spec.raise_after_first is not None:
                raise self.spec.raise_after_first
            for event in self.spec.stream_events[1:]:
                yield event
        finally:
            self.closed_streams += 1

    async def steer(self, _thread_id: str, request: object) -> bool:
        self.steered.append(str(request))
        return True

    def cancel(self, _thread_id: str) -> bool:
        return True

    async def list_sessions(self) -> list[SessionSummary]:
        if self.spec.list_error is not None:
            raise self.spec.list_error
        return list(self.spec.sessions)

    async def new_session(self) -> str:
        return "new-thread"

    async def load_messages_snapshot(self, _thread_id: str) -> MessagesSnapshotEvent:
        return MessagesSnapshotEvent(messages=[])

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> CompactionSummary:
        _ = keep_recent_messages
        self.compact_calls.append((thread_id, focus, model_override, fast_mode))
        if isinstance(self.spec.compact_result, Exception):
            raise self.spec.compact_result
        if self.spec.compact_result is not None:
            return self.spec.compact_result
        return CompactionSummary(
            thread_id=thread_id,
            compacted=True,
            messages_before=6,
            messages_after=2,
            cleared_tool_returns=0,
        )

    async def fork_session(
        self, thread_id: str, *, run_id: str | None = None, label: str | None = None
    ) -> ForkResult:
        _ = run_id
        self.fork_calls.append((thread_id, label))
        if self.spec.fork_error is not None:
            raise self.spec.fork_error
        return ForkResult(
            thread_id=f"{thread_id}-fork",
            parent_thread_id=thread_id,
            parent_run_id="r-parent",
            message_count=2,
            label=label,
        )

    def list_skills(self) -> list[str]:
        return []

    async def list_skill_summaries(self) -> list[SkillSummary]:
        return []

    async def render_skill_prompt(self, name: str, arguments: str = "") -> str:
        return f"{name}:{arguments}"


async def test_busy_controller_fallbacks_and_error_guards(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, session_db=tmp_path / "stub.db")

    rt_no_cp = _StubRuntime(_StubSpec(sessions=[SessionSummary(thread_id="t1", run_count=1)]))
    has_cp, cp = await resolve_busy_checkpoint(cast("AgentRuntime", rt_no_cp), "t1")
    assert (has_cp, cp) == (True, None)
    forked = await fork_busy_checkpoint(cast("AgentRuntime", rt_no_cp), "t1", None)
    assert forked.thread_id == "t1-fork"

    has_cp_none, cp_none = await resolve_busy_checkpoint(cast("AgentRuntime", rt_no_cp), "missing")
    assert (has_cp_none, cp_none) == (False, None)

    rt_list_err = _StubRuntime(
        _StubSpec(
            raise_on_first=ConcurrentRunError("busy"),
            list_error=RuntimeError("db offline"),
        )
    )
    app_err = PyApp(cast("AgentRuntime", rt_list_err), settings, thread_id="t1")
    async with app_err.run_test() as pilot:
        await pilot.pause()
        await _submit_composer(app_err, pilot, "preserve me")
        await _wait_for(
            lambda: any("could not check checkpoints: db offline" in n for n in _notices(app_err)),
            pilot,
        )
        assert app_err.query_one("#composer", Composer).text == "preserve me"

    rt_fork_err = _StubRuntime(
        _StubSpec(
            sessions=[SessionSummary(thread_id="t1", run_count=1)],
            raise_on_first=ConcurrentRunError("busy"),
            fork_error=LookupError("checkpoint vanished"),
        )
    )
    app_fork_err = PyApp(cast("AgentRuntime", rt_fork_err), settings, thread_id="t1")
    async with app_fork_err.run_test() as pilot:
        await pilot.pause()
        composer = app_fork_err.query_one("#composer", Composer)
        composer.load_text("already typed")
        restore_pending_submission(app_fork_err, app_fork_err._state, "old draft")
        assert composer.text == "old draft\n\nalready typed"

        await _submit_composer(app_fork_err, pilot, "retry draft")
        await _wait_for(lambda: isinstance(app_fork_err.screen, BusySessionModal), pilot)
        await pilot.press("down", "enter")
        await _wait_for(
            lambda: any(
                "Could not fork checkpoint: checkpoint vanished" in n
                for n in _notices(app_fork_err)
            ),
            pilot,
        )
        assert app_fork_err.query_one("#composer", Composer).text == "retry draft"

        await pilot.press("enter")
        await _wait_for(lambda: isinstance(app_fork_err.screen, BusySessionModal), pilot)
        app_fork_err._state.turn_state = switch_session(
            app_fork_err._state.turn_state, "other-thread"
        )
        await pilot.press("down", "enter")
        await _wait_for(
            lambda: any(
                "Session changed before fork could be applied." in n for n in _notices(app_fork_err)
            ),
            pilot,
        )
        assert app_fork_err.query_one("#composer", Composer).text == "retry draft"


async def test_busy_compact_no_checkpoint_and_fork_failure_paths(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, session_db=tmp_path / "compact.db")

    rt_empty = _StubRuntime(_StubSpec(sessions=[], compact_result=ConcurrentRunError("busy")))
    app1 = PyApp(cast("AgentRuntime", rt_empty), settings, thread_id="t-empty")
    async with app1.run_test() as pilot:
        await pilot.pause()
        await _submit_composer(app1, pilot, "/compact")
        await _wait_for(lambda: NO_CHECKPOINT_NOTICE in _notices(app1), pilot)
        assert not isinstance(app1.screen, BusySessionModal)

    rt_fail_fork = _StubRuntime(
        _StubSpec(
            sessions=[SessionSummary(thread_id="t1", run_count=1)],
            compact_result=ConcurrentRunError("busy"),
            fork_error=RuntimeError("fork boom"),
        )
    )
    app2 = PyApp(cast("AgentRuntime", rt_fail_fork), settings, thread_id="t1")
    async with app2.run_test() as pilot:
        await pilot.pause()
        await _submit_composer(app2, pilot, "/compact")
        await _wait_for(lambda: isinstance(app2.screen, BusySessionModal), pilot)
        await pilot.press("down", "enter")
        await _wait_for(
            lambda: any("Could not fork checkpoint: fork boom" in n for n in _notices(app2)),
            pilot,
        )

    rt_fail_compact = _StubRuntime(
        _StubSpec(
            sessions=[SessionSummary(thread_id="t1", run_count=1)],
            compact_result=ConcurrentRunError("busy"),
        )
    )
    app3 = PyApp(cast("AgentRuntime", rt_fail_compact), settings, thread_id="t1")
    async with app3.run_test() as pilot:
        await pilot.pause()
        await _submit_composer(app3, pilot, "/compact focus notes")
        await _wait_for(lambda: isinstance(app3.screen, BusySessionModal), pilot)
        rt_fail_compact.spec.compact_result = RuntimeError("compactor down")
        await pilot.press("down", "enter")
        await _wait_for(
            lambda: any("Compaction failed: compactor down" in n for n in _notices(app3)),
            pilot,
        )
        assert rt_fail_compact.compact_calls[-1][0] == "t1-fork"
        assert rt_fail_compact.compact_calls[-1][1] == "focus notes"


async def test_submission_admission_cancel_and_error_guards(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, session_db=tmp_path / "sub-guard.db")

    gate = asyncio.Event()
    rt_slow = _StubRuntime(
        _StubSpec(
            gate=gate,
            stream_events=[
                RunStartedEvent(thread_id="t1", run_id="r1"),
                RunFinishedEvent(thread_id="t1", run_id="r1"),
            ],
        )
    )
    app_slow = PyApp(cast("AgentRuntime", rt_slow), settings, thread_id="t1")
    async with app_slow.run_test() as pilot:
        await pilot.pause()
        app_slow._state.models_cache = [
            ModelCatalogEntry(
                spec="openai:gpt-5",
                provider="openai",
                model_id="gpt-5",
                reasoning_levels=["off", "high"],
            )
        ]
        stage_once(app_slow._state, "openai:gpt-5", reasoning_label="high")
        await _submit_composer(app_slow, pilot, "first")
        await rt_slow.started.wait()
        assert app_slow._submission.is_submitting
        await _submit_composer(app_slow, pilot, "second")
        await pilot.pause()
        assert len(app_slow._state.queued_prompts) == 1
        assert app_slow._active_task is not None
        app_slow._active_task.cancel()
        await pilot.pause()
        assert not app_slow._submission.is_submitting
        assert rt_slow.closed_streams == 1
        assert app_slow.query_one("#composer", Composer).text == "first\n\nsecond"
        assert len(app_slow._state.queued_prompts) == 0
        assert app_slow._state.pending_once is None

    err_gate = asyncio.Event()
    rt_adm_err = _StubRuntime(
        _StubSpec(gate=err_gate, raise_on_first=RuntimeError("boom on admit"))
    )
    app_adm_err = PyApp(cast("AgentRuntime", rt_adm_err), settings, thread_id="t1")
    async with app_adm_err.run_test() as pilot:
        await pilot.pause()
        app_adm_err._state.models_cache = [
            ModelCatalogEntry(
                spec="openai:gpt-5",
                provider="openai",
                model_id="gpt-5",
                reasoning_levels=["off", "high"],
            )
        ]
        stage_once(app_adm_err._state, "openai:gpt-5", reasoning_label="high")
        await _submit_composer(app_adm_err, pilot, "first")
        await rt_adm_err.started.wait()
        await _submit_composer(app_adm_err, pilot, "queued")
        await pilot.pause()
        app_adm_err.query_one("#composer", Composer).load_text("newer")
        err_gate.set()
        await _wait_for(
            lambda: any("Run failed: boom on admit" in n for n in _notices(app_adm_err)),
            pilot,
        )
        assert _user_prompts(app_adm_err) == []
        err_text = app_adm_err.query_one("#composer", Composer).text
        assert err_text == "first\n\nqueued\n\nnewer"
        assert len(app_adm_err._state.queued_prompts) == 0
        assert app_adm_err._state.pending_once is None


async def test_busy_pending_once_restored_on_stay_and_applied_once_on_fork(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, session_db=tmp_path / "sub-once.db")
    rt_once = _StubRuntime(
        _StubSpec(
            sessions=[SessionSummary(thread_id="t1", run_count=1)],
            busy_threads={"t1"},
            stream_events=[
                RunStartedEvent(thread_id="t1-fork", run_id="r1"),
                RunFinishedEvent(thread_id="t1-fork", run_id="r1"),
            ],
        )
    )
    app_once = PyApp(cast("AgentRuntime", rt_once), settings, thread_id="t1")
    async with app_once.run_test() as pilot:
        await pilot.pause()
        app_once._state.models_cache = [
            ModelCatalogEntry(
                spec="openai:gpt-5",
                provider="openai",
                model_id="gpt-5",
                reasoning_levels=["off", "high"],
            )
        ]
        armed = stage_once(app_once._state, "openai:gpt-5", reasoning_label="high")
        await _submit_composer(app_once, pilot, "once prompt")
        await _wait_for(lambda: isinstance(app_once.screen, BusySessionModal), pilot)
        await pilot.press("escape")
        await _wait_for(lambda: not isinstance(app_once.screen, BusySessionModal), pilot)
        assert app_once.query_one("#composer", Composer).text == "once prompt"
        assert app_once._state.pending_once == armed
        assert app_once._draft_override.display is True

        await pilot.press("enter")
        await _wait_for(lambda: isinstance(app_once.screen, BusySessionModal), pilot)
        await pilot.press("down", "enter")
        await _wait_for(lambda: _user_prompts(app_once) == ["once prompt"], pilot)
        fork_reqs = [req for req in rt_once.requests if req.thread_id == "t1-fork"]
        assert len(fork_reqs) == 1
        assert fork_reqs[0].model_override == "openai:gpt-5"
        assert fork_reqs[0].reasoning_effort == "high"
        assert app_once._state.pending_once is None

        await _submit_composer(app_once, pilot, "second on fork")
        await _wait_for(lambda: _user_prompts(app_once) == ["once prompt", "second on fork"], pilot)
        fork_reqs2 = [req for req in rt_once.requests if req.thread_id == "t1-fork"]
        assert len(fork_reqs2) == 2
        assert fork_reqs2[1].model_override is None
        assert fork_reqs2[1].reasoning_effort is None


async def test_submission_midstream_loss_unmount_and_queue_drain(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, session_db=tmp_path / "sub-drain.db")

    rt_lost = _StubRuntime(
        _StubSpec(
            stream_events=[RunStartedEvent(thread_id="t1", run_id="r1")],
            raise_after_first=ConcurrentRunError("lease stolen"),
        )
    )
    app_lost = PyApp(cast("AgentRuntime", rt_lost), settings, thread_id="t1")
    async with app_lost.run_test() as pilot:
        await pilot.pause()
        app_lost._state.enqueue_prompt("queued", "queued")
        await _submit_composer(app_lost, pilot, "owned then lost")
        await _wait_for(
            lambda: any("Session ownership lost: lease stolen" in n for n in _notices(app_lost)),
            pilot,
        )
        assert [item.pair for item in app_lost._state.queued_prompts] == [("queued", "queued")]

    gate2 = asyncio.Event()
    rt_unmount = _StubRuntime(
        _StubSpec(
            gate=gate2,
            stream_events=[
                RunStartedEvent(thread_id="t1", run_id="r1"),
                RunFinishedEvent(thread_id="t1", run_id="r1"),
            ],
        )
    )
    app_unmount = PyApp(cast("AgentRuntime", rt_unmount), settings, thread_id="t1")
    async with app_unmount.run_test() as pilot:
        await pilot.pause()
        await _submit_composer(app_unmount, pilot, "will unmount")
        await rt_unmount.started.wait()
        app_unmount._startup.unmounting = True
        gate2.set()
        if app_unmount._active_task is not None:
            await app_unmount._active_task
        assert _user_prompts(app_unmount) == []
        assert rt_unmount.closed_streams == 1

    rt_drain = _StubRuntime(
        _StubSpec(
            stream_events=[
                RunStartedEvent(thread_id="t1", run_id="r1"),
                RunFinishedEvent(thread_id="t1", run_id="r1"),
            ]
        )
    )
    app_drain = PyApp(cast("AgentRuntime", rt_drain), settings, thread_id="t1")
    async with app_drain.run_test() as pilot:
        await pilot.pause()
        app_drain._state.enqueue_prompt("queued second", "queued second")
        await _submit_composer(app_drain, pilot, "first turn")
        await _wait_for(lambda: _user_prompts(app_drain) == ["first turn", "queued second"], pilot)


async def test_execute_turn_midstream_runtime_error_cancel_and_settle(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, session_db=tmp_path / "turn.db")

    rt_err = _StubRuntime(
        _StubSpec(
            stream_events=[RunStartedEvent(thread_id="t1", run_id="r1")],
            raise_after_first=RuntimeError("midstream crash"),
        )
    )
    app_err = PyApp(cast("AgentRuntime", rt_err), settings, thread_id="t1")
    async with app_err.run_test() as pilot:
        await pilot.pause()
        card = ToolCallCard("call-1", "run_code")
        await app_err.query_one("#transcript").mount(card)
        await _submit_composer(app_err, pilot, "trigger error")
        await _wait_for(
            lambda: any("Run failed: midstream crash" in n for n in _notices(app_err)),
            pilot,
        )
        assert not card.classes.isdisjoint({"tool-done", "tool-error", "tool-neutral"})
        settle_unfinished_tool_cards(app_err.query_one("#transcript"))

    gate = asyncio.Event()

    class _CancelRuntime(_StubRuntime):
        async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
            _ = request
            yield RunStartedEvent(thread_id="t1", run_id="r1")
            self.started.set()
            await gate.wait()

    rt_cancel = _CancelRuntime()
    app_cancel = PyApp(cast("AgentRuntime", rt_cancel), settings, thread_id="t1")
    async with app_cancel.run_test() as pilot:
        await pilot.pause()
        await _submit_composer(app_cancel, pilot, "cancel midstream")
        await rt_cancel.started.wait()
        await pilot.pause()
        assert app_cancel._active_task is not None
        app_cancel._active_task.cancel()
        await _wait_for(lambda: "Interrupted" in _notices(app_cancel), pilot)

    rt_detach = _CancelRuntime()
    app_detach = PyApp(cast("AgentRuntime", rt_detach), settings, thread_id="t1")
    async with app_detach.run_test() as pilot:
        await pilot.pause()
        await _submit_composer(app_detach, pilot, "detach midstream")
        await rt_detach.started.wait()
        await pilot.pause()
        await app_detach.query_one("#transcript").remove()
        gate.set()
        if app_detach._active_task is not None:
            await app_detach._active_task
