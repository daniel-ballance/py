"""Cancellation, ACP/TUI abort recovery, and AG-UI/TUI/ACP/export/bridge projection tests."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

import pytest
from ag_ui.core import (
    ActivitySnapshotEvent,
    AssistantMessage,
    ToolCallResultEvent,
    ToolMessage,
    UserMessage,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    ToolEffectRecord,
    is_provider_valid,
)

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.core.session import recovery as recovery_mod
from py_agent.core.session.agui import dump_snapshot
from py_agent.core.session.interrupted import PartialTurn, save_interrupted_reply
from py_agent.core.session.recovery import RECOVERY_RUN_ID_KEY
from py_agent.core.session.store import load_thread_history, rename_thread
from py_agent.interfaces.acp.events import Projection
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.session.export import export_session_html, export_session_markdown
from py_agent.interfaces.tui.tools.split_cards import CodeModeCard, NestedCard
from py_agent.interfaces.tui.transcript.lifecycle import TranscriptScroll
from py_agent.interfaces.tui.transcript.replay import hydrate_snapshot_messages
from py_agent.interfaces.tui.transcript.widgets import AssistantMessageView, ToolCallCard
from py_agent.plugins.tool_activity import CODE_GROUP
from py_agent.protocol import RunRequest
from py_agent.providers._history_seed import (
    _RECOVERY_RUN_ID_KEY,
    render_turn_prompt,
    serialize_history_seed,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_T0 = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
_DEAD_PID = "999999"


def _always_dead(_pid: int, *, since: datetime) -> bool:
    return False


def _req(text: str, ts: datetime = _T0) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text, timestamp=ts)], timestamp=ts)


def _resp(text: str, ts: datetime = _T0) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)], timestamp=ts)


def _texts(msgs: list[ModelMessage]) -> list[str]:
    resps = [m for m in msgs if isinstance(m, ModelResponse)]
    return [p.content for m in resps for p in m.parts if isinstance(p, TextPart)]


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


async def test_graceful_text_cancellation_dedupe_and_rename_safety(tmp_path: Path) -> None:
    store = InMemoryStepStore()
    assert await save_interrupted_reply(store, "blank", "p", "   ") is False
    assert await save_interrupted_reply(store, "fresh", "p1", "partial 1") is True
    await rename_thread(store, "rename-only", "Named")
    assert await save_interrupted_reply(store, "rename-only", "p", "partial") is True
    await PartialTurn(interrupted={"c": {"calls": []}}).save(store, "missing", "p")
    await _reg(store, "no-snap-th", "no-snap")
    assert await save_interrupted_reply(store, "no-snap-th", "p2", "partial 2") is True
    await _reg(store, "req-only-th", "req-only")
    await _snap(store, "req-only-th", "req-only", [_req("p3")])
    assert await save_interrupted_reply(store, "req-only-th", "p3", "partial 3") is True
    await _reg(store, "same-text-th", "done-1")
    await _snap(store, "same-text-th", "done-1", [_req("first"), _resp("repeat me")])
    assert await save_interrupted_reply(store, "same-text-th", "second", "repeat me") is True
    same_text = await load_thread_history(store, "same-text-th")
    assert same_text is not None
    assert _texts(same_text) == ["repeat me", "repeat me"]

    interrupted_resp = ModelResponse(
        parts=[TextPart(content="Halfway answer")], timestamp=_T0, state="interrupted"
    )
    await _reg(store, "ren-dedupe", "r-int")
    await _snap(store, "ren-dedupe", "r-int", [_req("go"), interrupted_resp])
    await rename_thread(store, "ren-dedupe", "Renamed mid-turn")
    assert await save_interrupted_reply(store, "ren-dedupe", "go", "Halfway answer") is False
    assert await save_interrupted_reply(store, "ren-dedupe", "go", "Halfway") is True

    settings = PySettings(workspace=tmp_path, no_plugins=True, reasoning_effort=False)
    streaming = asyncio.Event()

    async def slow_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = info
        if "CANCEL_NOW" in str(messages[-1]):
            yield "Halfway answer"
            streaming.set()
            await asyncio.sleep(30)
        yield "Complete turn"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=slow_stream)) as runtime:

        async def consume(thread: str, prompt: str) -> None:
            async for _ in runtime.run_stream(RunRequest(thread_id=thread, prompt=prompt)):
                pass

        async def cancel_turn(thread: str, prompt: str) -> list[object]:
            streaming.clear()
            task = asyncio.create_task(consume(thread, prompt))
            async with asyncio.timeout(5):
                await streaming.wait()
                await asyncio.sleep(0.1)
                assert runtime.cancel(thread)
                await task
            snap = await runtime.load_messages_snapshot(thread)
            return [
                m.content for m in snap.messages if isinstance(m, (UserMessage, AssistantMessage))
            ]

        assert await cancel_turn("t-first", "CANCEL_NOW first") == [
            "CANCEL_NOW first",
            "Halfway answer",
        ]
        await consume("t-later", "normal first")
        assert await cancel_turn("t-later", "CANCEL_NOW second") == [
            "normal first",
            "Complete turn",
            "CANCEL_NOW second",
            "Halfway answer",
        ]


async def test_graceful_code_mode_cancellation_preserves_code_group(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, no_plugins=True, reasoning_effort=False)
    code = "await write_file(path='f.txt', content='ok')\nawait shell(command='sleep 5')"

    async def code_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = info
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield "done"

    group = None
    async with LocalRuntime(settings, model=FunctionModel(stream_function=code_stream)) as runtime:
        async for event in runtime.run_stream(RunRequest(thread_id="t-code", prompt="run")):
            if (
                isinstance(event, ActivitySnapshotEvent)
                and event.content.get("toolName") == "shell"
            ):
                assert runtime.cancel("t-code")
            if isinstance(event, ToolCallResultEvent):
                group = (event.metadata or {}).get(CODE_GROUP)
        assert group is not None
        saved = await runtime.load_messages_snapshot("t-code")
        tool_msgs = [m for m in saved.messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert (tool_msgs[0].metadata or {}).get(CODE_GROUP) == group


async def test_token_and_task_cancel_during_code_mode_recovers_unknown_effects(
    tmp_path: Path,
) -> None:
    settings = PySettings(workspace=tmp_path, no_plugins=True, reasoning_effort=False)
    code = "await write_file(path='a.txt', content='written')\nawait shell(command='sleep 30')"
    seen: list[list[ModelMessage]] = []

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        _ = info
        seen.append(list(messages))
        if len(seen) == 1:
            call = DeltaToolCall(
                name="run_code", json_args=json.dumps({"code": code}), tool_call_id="c-abort"
            )
            yield {0: call}
        else:
            yield "checked workspace"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn)) as runtime:
        in_shell = asyncio.Event()

        async def consume() -> None:
            async for event in runtime.run_stream(RunRequest(thread_id="abort", prompt="write a")):
                if (
                    isinstance(event, ActivitySnapshotEvent)
                    and event.content.get("toolName") == "shell"
                ):
                    in_shell.set()

        task = asyncio.create_task(consume())
        async with asyncio.timeout(10):
            await in_shell.wait()
            assert runtime.cancel("abort")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert (tmp_path / "a.txt").read_text() == "written"
        history = await load_thread_history(runtime._step_store, "abort")
        assert history is not None
        assert is_provider_valid(history)
        assert any("[Py recovery]" in text for text in _texts(history))
        snapshot = await runtime.load_messages_snapshot("abort")
        assert any(
            isinstance(m, AssistantMessage) and "[Py recovery]" in (m.content or "")
            for m in snapshot.messages
        )
        tool_msgs = [m for m in snapshot.messages if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert (tool_msgs[0].metadata or {}).get("py.tool_outcome") == "interrupted"

        (tmp_path / "a.txt").write_text("sentinel")
        async for _ in runtime.run_stream(RunRequest(thread_id="abort", prompt="what happened?")):
            pass
        assert (tmp_path / "a.txt").read_text() == "sentinel"
        assert any("[Py recovery]" in text for text in _texts(seen[-1]))


@pytest.mark.tui
async def test_downstream_agui_tui_acp_export_and_history_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert RECOVERY_RUN_ID_KEY == _RECOVERY_RUN_ID_KEY
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    store = InMemoryStepStore()
    frontier = [
        _req("edit calc"),
        ModelResponse(parts=[ToolCallPart("run_code", {"code": "x=1"}, "rc1")]),
    ]
    await _reg(store, "ui", "r-ui", {"owner_pid": _DEAD_PID})
    await _snap(store, "ui", "r-ui", frontier, "interrupted")
    await _eff(store, "r-ui", "rc1", "run_code")

    history = await load_thread_history(store, "ui")
    assert history is not None
    snapshot = dump_snapshot(history)
    tool_msg = next(m for m in snapshot.messages if isinstance(m, ToolMessage))
    assert (tool_msg.metadata or {}).get("py.tool_outcome") == "interrupted"
    assert CODE_GROUP not in (tool_msg.metadata or {})

    acp_updates = list(Projection(tmp_path).replay(snapshot))
    assert any(getattr(u, "status", None) == "failed" for u in acp_updates)
    assert any("[Py recovery]" in str(getattr(u, "content", "")) for u in acp_updates)

    assert "[Py recovery]" in export_session_html(snapshot, thread_id="ui", model="test")
    assert "[Py recovery]" in export_session_markdown(snapshot, thread_id="ui", model="test")

    settings = PySettings(workspace=tmp_path, no_plugins=True, reasoning_effort=False)
    app = PyApp(LocalRuntime(settings, model=TestModel()), settings)
    async with app.run_test(size=(100, 30)) as pilot:
        transcript = app.query_one("#transcript", TranscriptScroll)
        count, last_text = await hydrate_snapshot_messages(transcript, snapshot)
        await pilot.pause()
        assert count > 0
        assert last_text.startswith("[Py recovery]")
        cards = list(transcript.query(ToolCallCard))
        assert len(cards) == 1
        assert not cards[0].has_class("tool-error")
        assert "interrupted" in str(cards[0]._footer_view.render())
        assert isinstance(cards[0], CodeModeCard)
        assert list(cards[0].query(NestedCard)) == []
        assert any("[Py recovery]" in v.full_text for v in transcript.query(AssistantMessageView))

    own = ModelResponse(parts=[TextPart("own reply")], provider_name="claude")
    rec_msg = ModelResponse(
        parts=[TextPart("[Py recovery] notice")], metadata={RECOVERY_RUN_ID_KEY: "r-ui"}
    )
    bridged: list[ModelMessage] = [
        _req("first"),
        own,
        _resp("providerless partial"),
        rec_msg,
        _req("next"),
    ]
    assert "[Py recovery] notice" in serialize_history_seed(bridged)
    delta = render_turn_prompt(bridged, since=1, provider_name="claude")
    assert "[Py recovery] notice" in delta
    assert "providerless partial" not in delta
    assert delta.endswith("\n\nnext")
