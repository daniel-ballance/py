"""Headless Textual Pilot tests for local and remote busy-session modal and fork flows."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self, cast

import httpx2
import pytest
from ag_ui.core import BaseEvent, EventType
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from textual.app import App
from textual.widgets import OptionList

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.modals.busy_modal import BusyDecision, BusySessionModal
from py_agent.interfaces.tui.modals.model_modal import ModelSelectionResult
from py_agent.interfaces.tui.session.busy import (
    NO_CHECKPOINT_NOTICE,
    STAYED_NOTICE,
    PendingPrompt,
)
from py_agent.interfaces.tui.session.commands import SlashCommandRouter
from py_agent.interfaces.tui.session.history_commands import (
    BusyCompaction,
    compact_forked_thread,
    execute_compact,
    execute_fork,
    format_fork_notice,
)
from py_agent.interfaces.tui.session.ops import format_compaction_notice
from py_agent.interfaces.tui.session.selection import stage_once
from py_agent.interfaces.tui.transcript.turn import close_event_stream
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    Composer,
    SystemNoticeCard,
    UserMessageCard,
)
from py_agent.protocol import (
    AgentRuntime,
    CompactionSummary,
    ConcurrentRunError,
    ForkResult,
    ModelCatalogEntry,
    RunRequest,
)


def _settings(workspace: Path, *, session_db: Path) -> PySettings:
    return PySettings(
        workspace=workspace,
        session_db=session_db,
        enabled_plugins=("plan", "recall"),
        reasoning_effort=False,
    )


def _echo_model(reply: str = "child reply") -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


async def _collect(runtime: LocalRuntime, thread_id: str, prompt: str) -> None:
    events = [ev async for ev in runtime.run_stream(RunRequest(thread_id=thread_id, prompt=prompt))]
    assert events[-1].type == EventType.RUN_FINISHED


def _notices(app: PyApp) -> list[str]:
    return [str(card.render()) for card in app.query(SystemNoticeCard)]


def _user_prompts(app: PyApp) -> list[str]:
    return [card.prompt for card in app.query(UserMessageCard)]


def _assistant_texts(app: PyApp) -> list[str]:
    return [view.full_text for view in app.query(AssistantMessageView)]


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


class _ModalHostApp(App[None]):
    def __init__(self) -> None:
        super().__init__()
        self.decisions: list[BusyDecision | None] = []


async def test_busy_modal_defaults_to_stay_and_supports_escape_and_fork() -> None:
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        app.push_screen(BusySessionModal(), app.decisions.append)
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, BusySessionModal)
        options = modal.query_one("#busy-session-options", OptionList)
        assert options.highlighted == 0
        await pilot.press("enter")
        await pilot.pause()
        assert app.decisions == ["stay"]

        app.push_screen(
            BusySessionModal(action_label="Fork checkpoint and compact"),
            app.decisions.append,
        )
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.decisions == ["stay", "stay"]

        app.push_screen(BusySessionModal(), app.decisions.append)
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        assert app.decisions == ["stay", "stay", "fork"]


async def test_local_busy_prompt_stay_restores_draft_and_fork_runs_child(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "sessions.db"
    settings = _settings(ws, session_db=db)
    started, release = asyncio.Event(), asyncio.Event()
    block_next = False

    async def _holder_model(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        if block_next:
            started.set()
            await release.wait()
        yield "holder reply"

    rt1 = LocalRuntime(settings, model=FunctionModel(stream_function=_holder_model))
    rt2 = LocalRuntime(settings, model=_echo_model("forked child answer"))
    async with rt1:
        await _collect(rt1, "shared-t", "seed prompt")
        block_next = True
        holder = asyncio.create_task(_collect(rt1, "shared-t", "in flight"))
        await started.wait()
        try:
            app = PyApp(rt2, settings, thread_id="shared-t")
            async with app.run_test() as pilot:
                await pilot.pause(0.05)
                assert app._state.turn_state.session_id == "shared-t"
                assert _user_prompts(app) == ["seed prompt"]

                await _submit_composer(app, pilot, "draft while busy")
                await _wait_for(lambda: isinstance(app.screen, BusySessionModal), pilot)
                assert not app._state.turn_state.is_active
                assert _user_prompts(app) == ["seed prompt"]

                # Stay (default Escape) restores draft and leaves session unchanged.
                await pilot.press("escape")
                await _wait_for(lambda: STAYED_NOTICE in _notices(app), pilot)
                composer = app.query_one("#composer", Composer)
                assert composer.text == "draft while busy"
                assert app._state.turn_state.session_id == "shared-t"

                # Resubmit and choose "Fork checkpoint and run".
                await pilot.press("enter")
                await _wait_for(lambda: isinstance(app.screen, BusySessionModal), pilot)
                await pilot.press("down", "enter")
                await _wait_for(
                    lambda: (
                        app._state.turn_state.session_id != "shared-t"
                        and "forked child answer" in " ".join(_assistant_texts(app))
                    ),
                    pilot,
                )
                assert any(
                    f"Forked shared-t -> {app._state.turn_state.session_id}" in n
                    for n in _notices(app)
                )
                assert _user_prompts(app) == ["seed prompt", "draft while busy"]
        finally:
            release.set()
            await holder


async def test_local_busy_prompt_without_checkpoint_restores_draft_without_modal(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "sessions.db"
    settings = _settings(ws, session_db=db)
    started, release = asyncio.Event(), asyncio.Event()

    async def _blocking_model(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield "first reply"

    rt1 = LocalRuntime(settings, model=FunctionModel(stream_function=_blocking_model))
    rt2 = LocalRuntime(settings, model=_echo_model("never run"))
    async with rt1:
        holder = asyncio.create_task(_collect(rt1, "unsettled-t", "first turn"))
        await started.wait()
        try:
            app = PyApp(rt2, settings, thread_id="unsettled-t")
            async with app.run_test() as pilot:
                await pilot.pause(0.05)
                await _submit_composer(app, pilot, "keep my draft")
                await _wait_for(lambda: NO_CHECKPOINT_NOTICE in _notices(app), pilot)
                assert not isinstance(app.screen, BusySessionModal)
                assert not app._state.turn_state.is_active
                assert _user_prompts(app) == []
                assert app.query_one("#composer", Composer).text == "keep my draft"
        finally:
            release.set()
            await holder


async def test_remote_http_busy_prompt_and_busy_compact_fork_flows(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    db = tmp_path / "sessions.db"
    settings = _settings(ws, session_db=db)
    started, release = asyncio.Event(), asyncio.Event()
    block_next = False

    async def _server_model(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        if block_next:
            started.set()
            await release.wait()
        yield "remote answer"

    local = LocalRuntime(settings, model=FunctionModel(stream_function=_server_model))
    async with local:
        await _collect(local, "http-busy", "seed remote")
        transport = httpx2.ASGITransport(app=create_http_app(local))
        block_next = True
        holder = asyncio.create_task(_collect(local, "http-busy", "hold remote"))
        await started.wait()
        try:
            # 1) Remote busy /compact: stay, then fork-and-compact.
            remote_compact = RemoteHttpRuntime("http://testserver", transport=transport)
            app1 = PyApp(remote_compact, settings, thread_id="http-busy")
            async with app1.run_test() as pilot:
                await pilot.pause(0.05)
                await _submit_composer(app1, pilot, "/compact keep summary")
                await _wait_for(lambda: isinstance(app1.screen, BusySessionModal), pilot)
                await pilot.press("escape")
                await _wait_for(lambda: STAYED_NOTICE in _notices(app1), pilot)
                assert app1._state.turn_state.session_id == "http-busy"

                await _submit_composer(app1, pilot, "/compact keep summary")
                await _wait_for(lambda: isinstance(app1.screen, BusySessionModal), pilot)
                await pilot.press("down", "enter")
                await _wait_for(
                    lambda: (
                        app1._state.turn_state.session_id != "http-busy"
                        and any("compact" in n.lower() for n in _notices(app1))
                    ),
                    pilot,
                )

            # 2) Remote busy prompt: fork checkpoint over HTTP and run on child thread.
            block_next = False
            remote_prompt = RemoteHttpRuntime("http://testserver", transport=transport)
            app2 = PyApp(remote_prompt, settings, thread_id="http-busy")
            async with app2.run_test() as pilot:
                await pilot.pause(0.05)
                await _submit_composer(app2, pilot, "remote fork prompt")
                await _wait_for(lambda: isinstance(app2.screen, BusySessionModal), pilot)
                await pilot.press("down", "enter")
                await _wait_for(
                    lambda: (
                        app2._state.turn_state.session_id != "http-busy"
                        and "remote answer" in " ".join(_assistant_texts(app2))
                    ),
                    pilot,
                )
        finally:
            release.set()
            await holder


class _HistoryHelperRuntime:
    def __init__(self) -> None:
        self.fork_error: Exception | None = LookupError("missing thread")
        self.compact_result: CompactionSummary | Exception | None = None

    async def fork_session(
        self, thread_id: str, *, run_id: str | None = None, label: str | None = None
    ) -> ForkResult:
        _ = run_id
        if self.fork_error is not None:
            raise self.fork_error
        return ForkResult(
            thread_id=f"{thread_id}-fork",
            parent_thread_id=thread_id,
            parent_run_id="r-parent",
            message_count=2,
            label=label,
        )

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> CompactionSummary:
        _ = (keep_recent_messages, focus, model_override, fast_mode)
        if isinstance(self.compact_result, Exception):
            raise self.compact_result
        if self.compact_result is not None:
            return self.compact_result
        return CompactionSummary(
            thread_id=thread_id,
            compacted=True,
            messages_before=6,
            messages_after=2,
            cleared_tool_returns=0,
        )


async def test_history_command_and_stream_helpers() -> None:
    r_plain = ForkResult(thread_id="c1", parent_thread_id="p1", parent_run_id="r0", message_count=3)
    assert format_fork_notice(r_plain) == "Forked p1 -> c1 (3 messages)"
    r_labeled = ForkResult(
        thread_id="c2", parent_thread_id="p1", parent_run_id="r0", message_count=4, label="exp"
    )
    assert format_fork_notice(r_labeled) == "Forked p1 -> c2 [exp] (4 messages)"

    def _summary(*, compacted: bool, before: int, after: int, tid: str = "t1") -> CompactionSummary:
        return CompactionSummary(
            thread_id=tid,
            compacted=compacted,
            messages_before=before,
            messages_after=after,
            cleared_tool_returns=0,
        )

    assert format_compaction_notice(_summary(compacted=False, before=2, after=2)) == (
        "Session t1 is already compact (2 messages)."
    )
    assert format_compaction_notice(_summary(compacted=True, before=4, after=4)) == (
        "Context compacted. Kept 4 messages."
    )
    assert format_compaction_notice(_summary(compacted=True, before=8, after=3)) == (
        "Compacted t1 from 8 to 3 messages."
    )

    rt = _HistoryHelperRuntime()
    assert await execute_fork(cast("AgentRuntime", rt), "", "") == (
        None,
        "No active session to fork.",
    )
    assert await execute_fork(cast("AgentRuntime", rt), "t1", "lbl") == (None, "missing thread")
    router = SlashCommandRouter()
    fork_err_action = await router.dispatch(
        "/fork", runtime=cast("AgentRuntime", rt), current_model="", current_thread_id="t1"
    )
    assert fork_err_action.is_error
    assert fork_err_action.notice == "missing thread"
    rt.fork_error = None
    fork_res, fork_err = await execute_fork(cast("AgentRuntime", rt), "t1", "lbl")
    assert fork_err is None
    assert fork_res is not None
    assert fork_res.label == "lbl"

    assert await execute_compact(cast("AgentRuntime", rt), "", "", "openai:gpt-5") == (
        "No active session to compact.",
        True,
        None,
    )
    notice, is_err, busy = await execute_compact(
        cast("AgentRuntime", rt),
        "t1",
        "focus",
        ModelSelectionResult("openai:gpt-5", fast_mode=True),
    )
    assert notice == "Compacted t1 from 6 to 2 messages."
    assert not is_err
    assert busy is None

    rt.compact_result = ValueError("bad focus")
    notice_err, is_err2, busy2 = await execute_compact(cast("AgentRuntime", rt), "t1", "", "")
    assert notice_err == "Compaction failed: bad focus"
    assert is_err2
    assert busy2 is None

    rt.compact_result = ConcurrentRunError("busy")
    notice_b, is_err_b, pending_b = await execute_compact(cast("AgentRuntime", rt), "t1", "f", "")
    assert notice_b is None
    assert not is_err_b
    assert isinstance(pending_b, BusyCompaction)

    rt.compact_result = _summary(compacted=True, before=5, after=2, tid="t1-fork")
    ok_note, ok_err = await compact_forked_thread(cast("AgentRuntime", rt), "t1-fork", pending_b)
    assert ok_note == "Compacted t1-fork from 5 to 2 messages."
    assert not ok_err

    class _PlainAsyncIter:
        def __aiter__(self) -> Self:
            return self

        async def __anext__(self) -> BaseEvent:
            raise StopAsyncIteration

    await close_event_stream(_PlainAsyncIter())
    pending = PendingPrompt(thread_id="t", prompt="p", display_text="p", raw_draft="p")
    assert pending.thread_id == "t"


async def test_busy_stay_with_newer_text_and_queued_merges_without_rearming_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws, session_db=tmp_path / "busy-merge.db")
    admit_started, admit_gate = asyncio.Event(), asyncio.Event()
    holder_started, holder_release = asyncio.Event(), asyncio.Event()
    block_holder = False

    async def _model(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        if block_holder:
            holder_started.set()
            await holder_release.wait()
        yield "done"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_model)) as rt1:
        await _collect(rt1, "busy-merge", "seed")
        block_holder = True
        holder = asyncio.create_task(_collect(rt1, "busy-merge", "hold"))
        await holder_started.wait()
        try:
            async with LocalRuntime(settings, model=_echo_model()) as rt2:
                orig_stream = rt2.run_stream

                async def _gated_stream(req: RunRequest, /) -> AsyncIterator[BaseEvent]:
                    admit_started.set()
                    await admit_gate.wait()
                    async for ev in orig_stream(req):
                        yield ev

                monkeypatch.setattr(rt2, "run_stream", _gated_stream)
                app = PyApp(rt2, settings, thread_id="busy-merge")
                async with app.run_test() as pilot:
                    await pilot.pause()
                    app._state.models_cache = [
                        ModelCatalogEntry(
                            spec="openai:gpt-5",
                            provider="openai",
                            model_id="gpt-5",
                            reasoning_levels=["off", "high"],
                        )
                    ]
                    stage_once(app._state, "openai:gpt-5", reasoning_label="high")
                    await _submit_composer(app, pilot, "first")
                    await admit_started.wait()
                    await _submit_composer(app, pilot, "queued")
                    await pilot.pause()
                    app.query_one("#composer", Composer).load_text("newer")
                    admit_gate.set()
                    await _wait_for(lambda: isinstance(app.screen, BusySessionModal), pilot)
                    await pilot.press("escape")
                    await _wait_for(lambda: STAYED_NOTICE in _notices(app), pilot)
                    assert app.query_one("#composer", Composer).text == "first\n\nqueued\n\nnewer"
                    assert len(app._state.queued_prompts) == 0
                    assert app._state.pending_once is None
                    assert app._draft_override.display is False
        finally:
            holder_release.set()
            await holder
