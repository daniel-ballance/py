"""Plans flow through Code Mode, AG-UI, persisted checkpoints and compacted requests."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import ActivitySnapshotEvent, BaseEvent, EventType, ToolMessage
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelResponse,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.planning import PlanItem, SqlitePlanStore, TaskStatus

from py_agent.config import PySettings
from py_agent.core.agent import context
from py_agent.core.session import LocalRuntime, create_step_store
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.panels import PluginPanels, panel_lines
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.plugins.builtin.plan_view import render_tasks
from py_agent.protocol import AgentRuntime, RunRequest


@pytest.fixture
def settings(tmp_path: Path) -> PySettings:
    return PySettings(workspace=tmp_path, enabled_plugins=("plan",), project_trusted=True)


def _items() -> list[PlanItem]:
    return [
        PlanItem(id="a", content="Read the design", status=TaskStatus.completed),
        PlanItem(id="b", content="Run tests", status=TaskStatus.pending),
        PlanItem(
            id="c",
            content="Fix renderer",
            active_form="Fixing renderer",
            status=TaskStatus.in_progress,
        ),
        PlanItem(id="d", content="Publish", status=TaskStatus.cancelled),
    ]


def _write() -> str:
    return (
        "await write_plan(items=" + repr([item.model_dump(mode="json") for item in _items()]) + ")"
    )


def test_resolved_progress_and_original_numbering() -> None:
    items = _items()
    view = render_tasks(items)
    assert view.badge == "plan:2/4"
    header, *rows = view.text.splitlines()
    assert "━━━━━━──────  2/4 · 1 in progress" in header
    assert rows == [
        "  [X] 1. Read the design",
        "  [ ] 2. Run tests",
        "  [>] 3. Fixing renderer",
        "  [-] 4. Publish",
    ]
    assert view.row_styles == ["heading", "done", "normal", "active", "cancelled"]
    assert view.notice.index("Read the design") < view.notice.index("Fix renderer")
    assert view.notice.endswith("2/4 resolved · 1 completed · 1 cancelled")
    items[1].status = TaskStatus.cancelled
    items[2].status = TaskStatus.completed
    finished = render_tasks(items)
    assert not finished.text
    assert not finished.badge
    assert "4/4 resolved" in finished.notice
    assert render_tasks([]).notice == "No active plan items."


def test_long_list_keeps_plan_order_and_fits_terminal_cells() -> None:
    items = _items()
    items.extend(PlanItem(content="[b]字🪐" * 10 + "\ncheck") for _ in range(9))
    view = render_tasks(items)
    assert view.text.count("\n") == 11
    assert view.text.endswith("… 3 pending · /plan")
    assert "Publish" in view.text
    rows = panel_lines(view, 23)
    assert all(row.cell_length <= 23 for row in rows)
    assert "[b]字" in str(rows[5])
    assert str(rows[5]).endswith("…")
    assert all("\n" not in str(row) for row in rows)


def test_long_list_scrolls_to_first_open_step() -> None:
    items = [PlanItem(content=f"Step {n}", status=TaskStatus.completed) for n in range(1, 13)]
    items[9].status = TaskStatus.in_progress
    items[10].status = items[11].status = TaskStatus.pending
    rows = render_tasks(items).text.splitlines()[1:]
    assert rows[0] == "  … 2 earlier steps · /plan"
    assert rows[1] == "  [X]  3. Step 3"
    assert rows[8] == "  [>] 10. Step 10"
    assert rows[-1] == "  [ ] 12. Step 12"


class _Model(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=self.stream,
            profile=ModelProfile(context_window=200000, supports_compaction_on_demand=True),
        )
        self.history: list[list[ModelMessage]] = []
        self.code: str | None = None

    async def stream(
        self, messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        self.history.append(messages)
        if self.code is not None:
            code, self.code = self.code, None
            yield {
                0: DeltaToolCall(
                    name="run_code", json_args=json.dumps({"code": code}), tool_call_id="call_1"
                )
            }
        else:
            yield "Ready"

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        _ = instructions
        assert request_context.messages
        return ModelResponse(
            parts=[CompactionPart(provider_name=self.system, encrypted_content="opaque")],
            provider_name=self.system,
        )


async def _turn(
    runtime: AgentRuntime, model: _Model, code: str | None = None, thread: str = "main"
) -> list[BaseEvent]:
    model.code = code
    events = [
        ev async for ev in runtime.run_stream(RunRequest(thread_id=thread, prompt="Continue"))
    ]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]
    return events


async def _stored(settings: PySettings, thread: str) -> list[PlanItem]:
    return await SqlitePlanStore(str(settings.resolved_plan_db), session=thread).get_items()


async def test_historical_forks_preserve_task_identity_and_branch_independently(
    settings: PySettings,
) -> None:
    store = create_step_store(settings)
    model = _Model()
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        await _turn(runtime, model, _write())
        first = (await store.list_runs(conversation_id="main"))[-1].run_id
        await _turn(runtime, model, "await update_task_status(task_id='c',status='completed')")
        later = await _stored(settings, "main")
        assert later[2].status == "completed"
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        async with RemoteHttpRuntime("http://test", transport=transport) as remote:
            latest = await remote.fork_session("main")
            assert await _stored(settings, latest.thread_id) == later
            old = await remote.fork_session("main", run_id=first)
            assert await _stored(settings, old.thread_id) == _items()
            with pytest.raises(LookupError):
                await remote.fork_session(latest.thread_id, run_id=first)
            await _turn(
                remote,
                model,
                "await update_task_status(task_id='b',status='cancelled')",
                old.thread_id,
            )
            assert (await _stored(settings, old.thread_id))[1].status == "cancelled"
            assert await _stored(settings, "main") == later
            await remote.catalog.session_panel("plan", "main", "clear")
            cleared = await remote.fork_session("main")
            assert not await _stored(settings, cleared.thread_id)
            assert await _stored(settings, latest.thread_id) == later
            assert (
                await _stored(settings, (await remote.fork_session("main", run_id=first)).thread_id)
                == _items()
            )


@pytest.mark.parametrize("mode", ["automatic", "manual", "background"])
async def test_plan_present_on_first_compacted_request_and_checkpoint(
    settings: PySettings, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    used = 100
    monkeypatch.setattr(context, "estimate_context_tokens", lambda *_a, **_kw: used)
    if mode == "background":
        settings.enabled_plugins = ("plan", "background_compaction")
    store = create_step_store(settings)
    model = _Model()
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        await _turn(runtime, model, _write())
        if mode == "manual":
            assert (await runtime.compact_session("main")).compacted
            run = (await store.list_runs(conversation_id="main"))[-1]
            fork = await runtime.fork_session("main", run_id=run.run_id)
            assert await _stored(settings, fork.thread_id) == _items()
        elif mode == "background":
            used = 160000
            await _turn(runtime, model)
            async with asyncio.timeout(3):
                while True:
                    stats = runtime.session_info("main").background_compaction
                    assert stats is not None
                    if stats.state == "ready":
                        break
                    assert stats.state == "preparing"
                    await asyncio.sleep(0)
        used = 100 if mode == "manual" else 180000
        events = await _turn(runtime, model)
        if mode == "background":
            assert any(
                isinstance(ev, ActivitySnapshotEvent) and ev.content.get("background")
                for ev in events
            )
        parts = [part for msg in model.history[-1] for part in msg.parts]
        assert isinstance(parts[0], CompactionPart)
        assert isinstance(parts[-1], UserPromptPart)
        assert parts[-1].content == "Continue"
        assert str(parts).count("Fix renderer") == 1
        assert "written by the agent" in str(parts)
        assert not any(isinstance(part, ToolReturnPart) for part in parts)
        used = 100
        await _turn(runtime, model)
        assert sum(str(msg.parts).count("Fix renderer") for msg in model.history[-1]) == 1
        run = (await store.list_runs(conversation_id="main"))[-1]
        fork = await runtime.fork_session("main", run_id=run.run_id)
        assert await _stored(settings, fork.thread_id) == _items()


async def test_http_snapshots_keep_each_change_and_mixed_calls(settings: PySettings) -> None:
    model = _Model()
    async with LocalRuntime(settings, model=model) as runtime:
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        async with RemoteHttpRuntime("http://test", transport=transport) as remote:
            await _turn(remote, model, _write())
            await _turn(
                remote,
                model,
                "await list_files()\nawait update_task_status(task_id='c',status='completed')",
            )
            await _turn(
                remote,
                model,
                "print('other output')\nawait update_task_status(task_id='b',status='completed')",
            )
            snapshot = await remote.load_messages_snapshot("main")
            changes = [
                (msg.metadata or {})["py.panel_change"]
                for msg in snapshot.messages
                if isinstance(msg, ToolMessage)
            ]
            assert len(changes) == 3
            assert changes[0]["compact"]
            assert changes[0]["summary"] == "Plan created · 2/4 resolved"
            assert "[>] 3. Fix renderer" in changes[0]["detail"]
            assert not changes[1]["compact"]
            assert changes[1]["summary"] == "Step 3 completed · 3/4 resolved"
            assert "[X] 3. Fix renderer" in changes[1]["detail"]
            assert not changes[2]["compact"]
            assert changes[2]["summary"] == "Step 2 completed · 4/4 resolved"
            assert not (await remote.catalog.session_panel("plan", "main")).text


@pytest.mark.parametrize("clear_only", [False, True])
async def test_first_change_after_manual_compaction_keeps_step_number(
    settings: PySettings, *, clear_only: bool
) -> None:
    model = _Model()
    async with LocalRuntime(settings, model=model) as runtime:
        await _turn(runtime, model, f"print('x ' * 250)\n{_write()}" if clear_only else _write())
        result = await runtime.compact_session(
            "main", keep_recent_messages=0 if clear_only else None
        )
        assert result.compacted
        events = await _turn(
            runtime, model, "await update_task_status(task_id='b',status='completed')"
        )
        changes = [
            ev.content["change"]
            for ev in events
            if isinstance(ev, ActivitySnapshotEvent) and ev.activity_type == "py.panel_change"
        ]
        assert [change["summary"] for change in changes] == ["Step 2 completed · 3/4 resolved"]


async def test_recreate_same_plan_after_clear_records_a_new_change(settings: PySettings) -> None:
    model = _Model()
    async with LocalRuntime(settings, model=model) as runtime:
        await _turn(runtime, model, _write())
        await runtime.catalog.session_panel("plan", "main", "clear")
        events = await _turn(runtime, model, _write())
        assert any(
            isinstance(ev, ActivitySnapshotEvent)
            and ev.activity_type == "py.panel_change"
            and ev.content["change"]["summary"] == "Plan created · 2/4 resolved"
            for ev in events
        )


@pytest.mark.tui
async def test_live_and_resumed_tool_cards_expand_in_original_order(settings: PySettings) -> None:
    model = _Model()
    for fresh in (True, False):
        app = PyApp(LocalRuntime(settings, model=model), settings, thread_id="main")
        async with app.run_test(size=(94, 32)) as pilot:
            if fresh:
                model.code = _write()
                composer = app.query_one(Composer)
                composer.load_text("Show the checklist")
                await pilot.press("enter")
                if app._active_task is not None:
                    await app._active_task
            await pilot.pause()
            panel = app.query_one(PluginPanels)
            assert panel.badges() == "plan:2/4"
            assert "[>] 3. Fixing renderer" in str(panel.render())
            group, card = app.query(ToolCallCard)
            assert "codemode · 1 call" in str(group._header_view.render())
            assert not group._result_view.display
            assert "✓" in str(card._header_view.render())
            assert "Plan created · 2/4 resolved" in str(card._header_view.render())
            assert card.size.height == 1
            assert not card._result_view.display
            assert not card._footer_view.display
            card.on_click()
            assert card._result_view.display
            body = str(card._result_view.render())
            assert body.index("Read the design") < body.index("Fix renderer")
            card.on_click()
            assert not card._result_view.display
            await pilot.resize_terminal(94, 11)
            await pilot.pause()
            assert "… /plan" in str(panel.render())
            await pilot.resize_terminal(94, 32)
            await pilot.pause()
            assert "… /plan" not in str(panel.render())
            assert "[-] 4. Publish" in str(panel.render())
            await pilot.resize_terminal(36, 30)
            await pilot.pause()
            assert "…" in str(panel.render())
            await pilot.resize_terminal(94, 32)
            await pilot.pause()
            assert "1 in progress" in str(panel.render())
