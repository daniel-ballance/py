"""Exercise recall through real Code Mode and persisted StepPersistence boundaries."""

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path
from typing import Literal, cast

import httpx2
import pytest
from acp.experimental.v2 import schema as acp
from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    RunFinishedEvent,
    ToolCallResultEvent,
    ToolMessage,
)
from pydantic_ai import Agent, Tool
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelResponse,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    StepStore,
)
from pydantic_ai_harness.work_log import InMemoryWorkLogStore
from textual.app import App
from textual.widgets import OptionList, Static

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime, create_step_store, load_thread_history
from py_agent.interfaces.acp.events import Projection
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui.modals.session_modal import SessionPickerModal
from py_agent.plugins.builtin.recall import (
    PublicHistory,
    PublicSnapshots,
    PublicWorkLog,
    RecallPlugin,
)
from py_agent.plugins.builtin.recall_store import SqliteWorkLog
from py_agent.plugins.recall_view import RECALL_TOOLS
from py_agent.plugins.tool_activity import CODE_GROUP, CodeGroup
from py_agent.protocol import AgentRuntime, ConcurrentRunError, RunRequest, SessionSummary

_HISTORY = 'await search_conversation_history(query="codename")'
_LOG = 'await search_work_log(query="pollen")'
_READ = 'text = await read_file(path="data")\n42'


class _Model(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=self.stream,
            profile=ModelProfile(
                supports_compaction_on_demand=True, compaction_instructions="replaces_prompt"
            ),
        )
        self.instructions = ""
        self.history: list[ModelMessage] = []

    async def stream(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        self.instructions = info.instructions or ""
        self.history = messages
        loaded = any(
            isinstance(p, ToolReturnPart) and p.tool_name == "load_capability"
            for p in messages[-1].parts
        )
        asked = messages[-3 if loaded else -1].parts
        prompt = next((str(p.content) for p in asked if isinstance(p, UserPromptPart)), "")
        code = prompt.removeprefix("run: ")
        if code == prompt:
            yield "Done"
        elif loaded or "await read_file" in code:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "recall"}')}

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        assert request_context.messages
        assert instructions is None
        return ModelResponse(
            parts=[CompactionPart(provider_name=self.system, encrypted_content="routing rules")],
            provider_name=self.system,
        )


async def _turn(runtime: AgentRuntime, thread: str, prompt: str) -> list[BaseEvent]:
    events = []
    async for event in runtime.run_stream(RunRequest(thread_id=thread, prompt=prompt)):
        events.append(event)
        await asyncio.sleep(0.002)
    assert isinstance(events[-1], RunFinishedEvent), events[-1]
    return events


async def _call(runtime: AgentRuntime, thread: str, code: str) -> str:
    events = await _turn(runtime, thread, "run: " + code)
    return [str(e.content) for e in events if isinstance(e, ToolCallResultEvent)][-1]


async def test_recall_tools_load_on_demand(tmp_path: Path) -> None:
    model = _Model()
    async with LocalRuntime(PySettings(workspace=tmp_path), model=model) as runtime:
        info = runtime.session_info("a")
        assert "recall" in info.deferred_capabilities
        assert not set(RECALL_TOOLS).intersection(info.nested_tool_names)
        await _turn(runtime, "a", "codename BLUEBIRD")
        assert "search_conversation_history" not in model.instructions
        assert "BLUEBIRD" in await _call(runtime, "a", _HISTORY)
        assert "search_conversation_history" in model.instructions + str(model.history)


@pytest.mark.integration
async def test_recall_survives_compaction_restart_and_branch_boundaries(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path)
    store = create_step_store(settings)
    model = _Model()
    path = tmp_path / "data"
    path.write_text("pollen saffron")
    async with LocalRuntime(settings, model=model) as runtime:
        await _turn(runtime, "a", "codename BLUEBIRD")
        assert await _call(runtime, "a", _READ) == "42"
        assert (await runtime.compact_session("a")).compacted
        selected = (await store.list_runs(conversation_id="a"))[-1].run_id
        path.write_text("pollen later")
        await _turn(runtime, "a", "codename FUTURE")
        await _call(runtime, "a", _READ)
        child = (await runtime.fork_session("a", run_id=selected)).thread_id
        sibling = (await runtime.fork_session("a", run_id=selected)).thread_id
        await _turn(runtime, sibling, "codename SIBLING")
        path.write_text("pollen cousin")
        await _call(runtime, sibling, _READ)
        assert "BLUEBIRD" in await _call(runtime, "a", _HISTORY)
    path.unlink()
    async with LocalRuntime(settings, model=_Model()) as runtime:
        before = await load_thread_history(store, child)
        assert "BLUEBIRD" not in str(before)
        assert "routing rules" in str(before)
        assert await runtime.catalog.delete_session("a")
        found = await _call(runtime, child, _HISTORY)
        assert "BLUEBIRD" in found
        assert "FUTURE" not in found
        assert "SIBLING" not in found
        logs = await _call(runtime, child, _LOG)
        assert "saffron" in logs
        assert "later" not in logs
        assert "cousin" not in logs
        assert "saffron" in await _call(runtime, child, "await read_work_log(seq=1)")
        assert "BLUEBIRD" not in await _call(runtime, "other", _HISTORY)
        foreign = _HISTORY[:-1] + f",run_id={selected!r})"
        assert "BLUEBIRD" not in await _call(runtime, "other", foreign)
        assert not json.loads(await _call(runtime, "other", _LOG))["matches"]
    disabled = PySettings(workspace=tmp_path, disabled_plugins=("recall",))
    async with LocalRuntime(disabled, model=_Model()) as runtime:
        assert "recall" not in runtime.session_info(child).deferred_capabilities
        assert await runtime.catalog.delete_session(child)
    with closing(sqlite3.connect(settings.resolved_session_db)) as db:
        for key in ("a", child):
            assert not db.execute("SELECT seq FROM py_work_log WHERE thread=?", (key,)).fetchall()
            assert not db.execute(
                "SELECT 1 FROM conversation_search_runs JOIN runs USING(run_id) "
                "WHERE conversation_id=?",
                (key,),
            ).fetchall()
            assert not db.execute(
                "SELECT 1 FROM conversation_search_messages JOIN runs USING(run_id) "
                "WHERE conversation_id=?",
                (key,),
            ).fetchall()
        assert db.execute("SELECT seq FROM py_work_log WHERE thread=?", (sibling,)).fetchone()


async def test_snapshot_fallback_and_public_only(tmp_path: Path) -> None:
    store = InMemoryStepStore()
    async with LocalRuntime(PySettings(workspace=tmp_path), model=_Model(), step_store=store) as rt:
        await _turn(rt, "one", "codename BELUGA")
        assert "BELUGA" in await _call(rt, "one", _HISTORY)
        (tmp_path / "data").write_text("pollen")
        await _call(rt, "one", _READ)
        child = await rt.fork_session("one")
        assert "pollen" in await _call(rt, child.thread_id, _LOG)
        assert await rt.catalog.delete_session("one")
    assert RecallPlugin().build(cast("StepStore", object()), InMemoryWorkLogStore()) == []
    record = (await store.list_runs(conversation_id="one"))[0]
    messages = await PublicSnapshots(store).run_history(run_id=record.run_id)
    assert "BELUGA" in str(messages)


@pytest.mark.integration
async def test_recall_remote_and_acp_replay(tmp_path: Path) -> None:
    async with LocalRuntime(PySettings(workspace=tmp_path), model=_Model()) as local:
        transport = httpx2.ASGITransport(app=create_http_app(local))
        async with RemoteHttpRuntime("http://testserver", transport=transport) as remote:
            await _turn(remote, "remote", "codename PENGUIN")
            events = await _turn(remote, "remote", "run: " + _HISTORY)
            snap = await remote.load_messages_snapshot("remote")
    results = [e for e in events if isinstance(e, ToolCallResultEvent)]
    group = CodeGroup.model_validate((results[-1].metadata or {})[CODE_GROUP])
    row = group.calls[0]
    assert "PENGUIN" in row.card_output
    assert "[run:" not in row.card_output
    assert any(
        isinstance(e, ActivitySnapshotEvent) and e.content.get("summary") == row.summary
        for e in events
    )
    saved = [m for m in snap.messages if isinstance(m, ToolMessage)][-1]
    assert (saved.metadata or {})[CODE_GROUP] == group.model_dump()
    projection = Projection(tmp_path)
    streamed = [update for e in events for update in projection.event(e)]
    for updates in (streamed, list(Projection(tmp_path).replay(snap))):
        calls = [
            u
            for u in updates
            if isinstance(u, acp.SessionToolCallUpdate) and u.status == "completed"
        ]
        assert any(
            u.title == row.summary and u.kind == "search" and "PENGUIN" in str(u.content)
            for u in calls
        )
        assert "[run:" not in str(calls)


async def test_idempotent_tool_records(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path)
    path = tmp_path / "data"
    path.write_text("pollen")
    async with LocalRuntime(settings, model=_Model()) as rt:
        await _call(rt, "one", _READ)
    log = SqliteWorkLog(settings.resolved_session_db)
    assert log.locate("one") is None
    (entry,) = await log.read("one")
    assert await asyncio.gather(*(log.append("one", entry) for _ in range(3))) == [1, 1, 1]
    assert await log.read("one", 1, 2) == [entry]
    assert await log.read("one", 2) == []


@pytest.mark.parametrize("visibility", ["redacted", "private"])
async def test_private_tools_cannot_be_recovered(
    visibility: Literal["redacted", "private"], tmp_path: Path
) -> None:
    def internal() -> str:
        return "hidden_value"

    log = InMemoryWorkLogStore()
    agent = Agent(
        TestModel(call_tools=["internal"]),
        tools=[Tool(internal, ui_visibility=visibility)],
        capabilities=[PublicWorkLog(log, record_text=False)],
    )
    result = await agent.run("check", conversation_id="sensitive")
    assert await log.read("sensitive") == []
    history = [
        m
        for m in result.all_messages()
        if any(isinstance(part, ToolReturnPart) for part in m.parts)
    ]
    assert "hidden_value" in str(history)
    store = create_step_store(PySettings(workspace=tmp_path))
    await store.register_run(RunRecord(run_id="secret-call", conversation_id="sensitive"))
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="secret-call",
            conversation_id="sensitive",
            step_index=0,
            messages=history,
            state="complete",
        )
    )
    assert not await PublicSnapshots(store).run_history(run_id="secret-call")
    assert not await PublicHistory(store).search(
        "hidden_value", conversation_id="sensitive", run_id=None, limit=5, context_lines=0
    )


async def test_cannot_delete_while_a_turn_is_recording(tmp_path: Path) -> None:
    async with LocalRuntime(PySettings(workspace=tmp_path), model=_Model()) as runtime:
        await _turn(runtime, "busy", "codename PERIWINKLE")
        events = []
        async for event in runtime.run_stream(
            RunRequest(thread_id="busy", prompt="run: " + _HISTORY)
        ):
            if not events:
                with pytest.raises(ConcurrentRunError, match="busy"):
                    await runtime.catalog.delete_session("busy")
                with pytest.raises(ConcurrentRunError, match="busy"):
                    await runtime.compact_session("busy")
                transport = httpx2.ASGITransport(app=create_http_app(runtime))
                async with RemoteHttpRuntime("http://testserver", transport=transport) as remote:
                    with pytest.raises(ConcurrentRunError, match="busy"):
                        await remote.catalog.delete_session("busy")
            events.append(event)
        assert isinstance(events[-1], RunFinishedEvent)
        assert any(
            isinstance(e, ToolCallResultEvent) and "PERIWINKLE" in str(e.content) for e in events
        )
        assert await runtime.catalog.delete_session("busy")


@pytest.mark.tui
async def test_session_picker_reports_a_busy_session_instead_of_crashing() -> None:
    async def on_delete(thread_id: str) -> bool:
        msg = f"Thread '{thread_id}' is busy."
        raise ConcurrentRunError(msg)

    sessions = [SessionSummary(thread_id=t, run_count=1) for t in ("active", "other")]
    app: App[None] = App()
    async with app.run_test() as pilot:
        modal = SessionPickerModal(sessions, "active", on_delete=on_delete)
        app.push_screen(modal)
        await pilot.pause()
        options = modal.query_one("#session-list", OptionList)
        options.highlighted = next(
            i for i in range(options.option_count) if options.get_option_at_index(i).id == "other"
        )
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert "busy" in str(modal.query_one("#session-status", Static).render())
        assert options.option_count == len(sessions)
