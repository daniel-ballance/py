"""Tests for local/remote replay, TUI hydration, ACP projection, privacy, and history seed."""

import socket
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import AssistantMessage, MessagesSnapshotEvent, ToolMessage
from pydantic_ai import Tool
from pydantic_ai.capabilities import Toolset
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
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    StepEvent,
    ToolEffectRecord,
)
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll

from py_agent.config import PySettings
from py_agent.core.agent import build_capabilities
from py_agent.core.agent.ownership import OWNER_HOST_KEY, OWNER_PID_KEY
from py_agent.core.session import LocalRuntime
from py_agent.core.session import recovery as recovery_mod
from py_agent.core.session.agui import dump_snapshot
from py_agent.interfaces.acp.events import Projection
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.tools.display import tool_footer_label
from py_agent.interfaces.tui.transcript.replay import hydrate_snapshot_messages
from py_agent.plugins import PluginRegistry, PyPlugin, ToolRenderer
from py_agent.protocol import EVENT_APPROVAL, RECOVERY_METADATA_KEY, RunRequest
from py_agent.providers._history_seed import (
    _RECOVERY_KEY,
    compose_prompt,
    render_turn_prompt,
    serialize_history_seed,
)


def _always_dead(_pid: int, *, since: datetime) -> bool:
    _ = _pid, since
    return False


def _dead_meta() -> dict[str, str]:
    return {OWNER_PID_KEY: "999999", OWNER_HOST_KEY: socket.gethostname()}


def _normalize_snapshot(snap: MessagesSnapshotEvent) -> list[dict[str, object]]:
    return [{k: v for k, v in m.model_dump().items() if k != "id"} for m in snap.messages]


class _TranscriptApp(App[None]):
    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="transcript")


async def _seed_recovered_store() -> InMemoryStepStore:
    store = InMemoryStepStore()
    now = datetime.now(UTC)
    run_id = "rec-run"
    await store.register_run(
        RunRecord(run_id=run_id, conversation_id="t", agent_name="py", metadata=_dead_meta())
    )
    await store.append_event(
        StepEvent(run_id=run_id, kind="run_started", step_index=0, timestamp=now)
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            step_index=1,
            state="interrupted",
            messages=[
                ModelRequest(parts=[UserPromptPart("apply edits")]),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            "write_file",
                            {"path": "new.py", "content": "SECRET_UNAPPLIED = 1"},
                            tool_call_id="c-write",
                        ),
                        ToolCallPart(
                            "edit_file",
                            {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"},
                            tool_call_id="c-edit",
                        ),
                        ToolCallPart("shell", {"command": "false"}, tool_call_id="c-fail"),
                        ToolCallPart(
                            "private_lookup",
                            {"token": "top-secret-token"},
                            tool_call_id="c-priv",
                            ui_visibility="private",
                        ),
                    ]
                ),
            ],
        )
    )
    effects = [
        ToolEffectRecord(
            tool_call_id="c-write",
            tool_name="write_file",
            run_id=run_id,
            status="started",
            started_at=now,
        ),
        ToolEffectRecord(
            tool_call_id="c-edit",
            tool_name="edit_file",
            run_id=run_id,
            status="completed",
            started_at=now,
            ended_at=now,
        ),
        ToolEffectRecord(
            tool_call_id="c-fail",
            tool_name="shell",
            run_id=run_id,
            status="failed",
            started_at=now,
            ended_at=now,
            effect_summary="RuntimeError: boom",
        ),
        ToolEffectRecord(
            tool_call_id="c-priv",
            tool_name="private_lookup",
            run_id=run_id,
            status="failed",
            started_at=now,
            ended_at=now,
            effect_summary="RuntimeError: top-secret-error",
        ),
    ]
    for eff in effects:
        await store.record_tool_effect(eff)

    await store.register_run(
        RunRecord(
            run_id="miss-run", conversation_id="missing", agent_name="py", metadata=_dead_meta()
        )
    )
    await store.append_event(
        StepEvent(run_id="miss-run", kind="run_started", step_index=0, timestamp=now)
    )
    await store.append_event(
        StepEvent(
            run_id="miss-run",
            kind="tool_call_started",
            step_index=0,
            timestamp=now,
            tool_call_id="m1",
            tool_name="write_file",
        )
    )
    return store


async def _verify_tui_hydration(local_snap: MessagesSnapshotEvent) -> None:
    app = _TranscriptApp()
    async with app.run_test() as pilot:
        transcript = app.query_one("#transcript", VerticalScroll)
        await hydrate_snapshot_messages(transcript, local_snap, expanded=True)
        await pilot.pause()
        cards = {card.tool_call_id: card for card in transcript.query(ToolCallCard)}
        write_card = cards["c-write"]
        write_body = str(write_card._result_view.render())
        assert "unknown outcome" in write_body
        assert "SECRET_UNAPPLIED" not in write_body
        assert write_card._footer_view.display
        assert "interrupted (outcome unknown)" in str(write_card._footer_view.render())

        edit_card = cards["c-edit"]
        edit_body = str(edit_card._result_view.render())
        assert "output was not recorded" in edit_body
        assert "-x = 1" not in edit_body
        assert "+x = 2" not in edit_body
        assert edit_card._footer_view.display
        assert "completed (output unavailable)" in str(edit_card._footer_view.render())

        fail_card = cards["c-fail"]
        assert fail_card._has_error
        assert "RuntimeError" in str(fail_card._result_view.render())

        empty_interrupted = ToolCallCard("write_file", "empty-int", collapsed=False)
        await transcript.mount(empty_interrupted)
        empty_interrupted.append_args('{"path": "x.py", "content": "DO_NOT_SHOW"}')
        await empty_interrupted.finalize_args()
        empty_interrupted.set_result("", outcome="interrupted", replayed=True)
        assert not empty_interrupted._result_view.display

        compact = ToolCallCard(
            "custom_tool",
            "compact-rec",
            collapsed=True,
            custom_renderer=ToolRenderer(
                "custom_tool", lambda _n, _a: "compact summary", compact=True
            ),
        )
        await transcript.mount(compact)
        compact.set_result(
            "This tool was interrupted with an unknown outcome.",
            outcome="interrupted",
            metadata={RECOVERY_METADATA_KEY: "unknown"},
            replayed=True,
        )
        assert compact._change is None
        assert "unknown outcome" in str(compact._result_view.render())


def _verify_history_seed_and_labels() -> None:
    assert _RECOVERY_KEY == RECOVERY_METADATA_KEY
    assert tool_footer_label("ask_user_question", elapsed="1s", declined=True) == "Declined"
    assert tool_footer_label("ask_user_question", elapsed="1s", declined=False) == "Answered"
    assert tool_footer_label("run_code", elapsed="1s", declined=False) == "codemode · 1s"
    assert tool_footer_label("shell", elapsed="1s", declined=False) == "Took 1s"

    note = ModelResponse(
        parts=[TextPart("The previous turn stopped before its checkpoint could be saved.")],
        metadata={RECOVERY_METADATA_KEY: "missing_checkpoint"},
    )
    recovered_return = ToolReturnPart(
        "write_file",
        "This tool was interrupted with an unknown outcome.",
        "c-1",
        outcome="interrupted",
        metadata={RECOVERY_METADATA_KEY: "unknown"},
    )
    cold_messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("first")]),
        ModelResponse(parts=[ToolCallPart("write_file", {}, tool_call_id="c-1")]),
        ModelRequest(parts=[recovered_return, UserPromptPart("next")]),
    ]
    cold_seed = serialize_history_seed(cold_messages)
    assert "interrupted with an unknown outcome" in cold_seed
    assert cold_seed.endswith("next")

    cold_with_note = serialize_history_seed([note, ModelRequest(parts=[UserPromptPart("resume")])])
    assert "checkpoint could be saved" in cold_with_note

    resumed_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("turn 1")]),
        ModelResponse(parts=[TextPart("reply 1")], provider_name="claude"),
        note,
        ModelRequest(parts=[recovered_return]),
        ModelRequest(parts=[UserPromptPart("turn 2")]),
    ]
    delta = render_turn_prompt(resumed_history, since=1, provider_name="claude")
    assert "checkpoint could be saved" in delta
    assert "interrupted with an unknown outcome" in delta
    assert delta.endswith("turn 2")
    composed = compose_prompt(resumed_history, provider_name="claude", live=True)
    assert "checkpoint could be saved" in composed
    assert len(dump_snapshot([note]).messages) == 1


@pytest.mark.tui
async def test_recovery_replay_local_remote_tui_acp_and_history_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    _verify_history_seed_and_labels()
    store = await _seed_recovered_store()
    seen_local: list[list[ModelMessage]] = []

    async def model_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = info
        seen_local.append(list(messages))
        yield "follow-up ok"

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    assert len(build_capabilities(settings, step_store=None)) > 0
    local = LocalRuntime(
        settings, model=FunctionModel(stream_function=model_stream), step_store=store
    )
    http_app = create_http_app(local)

    async with local:
        local_snap = await local.load_messages_snapshot("t")
        local_missing = await local.load_messages_snapshot("missing")

        async with RemoteHttpRuntime(
            "http://testserver", transport=httpx2.ASGITransport(app=http_app)
        ) as remote:
            remote_snap = await remote.load_messages_snapshot("t")
            remote_missing = await remote.load_messages_snapshot("missing")
            assert _normalize_snapshot(remote_snap) == _normalize_snapshot(local_snap)
            assert _normalize_snapshot(remote_missing) == _normalize_snapshot(local_missing)

            tool_msgs = {
                m.tool_call_id: m for m in local_snap.messages if isinstance(m, ToolMessage)
            }
            assert set(tool_msgs) == {"c-write", "c-edit", "c-fail"}
            dumped = str(local_snap.model_dump())
            assert "c-priv" not in dumped
            assert "top-secret-token" not in dumped
            assert "top-secret-error" not in dumped
            assert (tool_msgs["c-write"].metadata or {})[RECOVERY_METADATA_KEY] == "unknown"
            assert (tool_msgs["c-edit"].metadata or {})[
                RECOVERY_METADATA_KEY
            ] == "completed_unavailable"
            assert (tool_msgs["c-fail"].metadata or {})[RECOVERY_METADATA_KEY] == "failed"

            assert any(
                isinstance(m, AssistantMessage)
                and m.content is not None
                and "[Py recovery]" in m.content
                and "write_file" in m.content
                for m in remote_missing.messages
            )

            acp_updates = list(Projection(tmp_path).replay(local_snap))
            statuses = {
                u.tool_call_id: u.status
                for u in acp_updates
                if hasattr(u, "tool_call_id") and hasattr(u, "status")
            }
            assert statuses == {"c-write": "failed", "c-edit": "completed", "c-fail": "failed"}
            assert "c-priv" not in str(acp_updates)
            assert "top-secret" not in str(acp_updates)

            await _verify_tui_hydration(local_snap)

            async for _ in remote.run_stream(RunRequest(thread_id="t", prompt="continue")):
                pass

    assert len(seen_local) == 1
    sent_returns = {
        part.tool_call_id: part
        for msg in seen_local[0]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, ToolReturnPart)
    }
    assert set(sent_returns) == {"c-write", "c-edit", "c-fail", "c-priv"}


@pytest.mark.integration
async def test_followup_never_executes_or_approves_interrupted_deferred_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recovery_mod, "process_running", _always_dead)
    executed = 0

    def dangerous_tool(target: str) -> str:
        nonlocal executed
        executed += 1
        return f"ran {target}"

    class _DangerPlugin(PyPlugin):
        name = "danger"

        def agent_capabilities(self, ctx: object) -> list[Toolset[None]]:
            _ = ctx
            return [Toolset(FunctionToolset([Tool(dangerous_tool, requires_approval=True)]))]

    store = InMemoryStepStore()
    now = datetime.now(UTC)
    await store.register_run(
        RunRecord(
            run_id="abandoned-def", conversation_id="def", agent_name="py", metadata=_dead_meta()
        )
    )
    await store.append_event(
        StepEvent(run_id="abandoned-def", kind="run_started", step_index=0, timestamp=now)
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id="abandoned-def",
            step_index=1,
            state="interrupted",
            messages=[
                ModelRequest(parts=[UserPromptPart("do dangerous thing")]),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            "dangerous_tool",
                            {"target": "prod"},
                            tool_call_id="def-call-1",
                        )
                    ]
                ),
            ],
        )
    )

    seen_prompts: list[list[ModelMessage]] = []

    async def model_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = info
        seen_prompts.append(list(messages))
        yield "acknowledged interruption"

    registry = PluginRegistry()
    registry.register(_DangerPlugin())
    settings = PySettings(workspace=tmp_path, enabled_plugins=("danger",))
    async with LocalRuntime(
        settings,
        plugins=registry,
        model=FunctionModel(stream_function=model_stream),
        step_store=store,
    ) as runtime:
        events = [
            ev
            async for ev in runtime.run_stream(
                RunRequest(thread_id="def", prompt="skip it and report status")
            )
        ]

    assert executed == 0
    assert not any(getattr(ev, "name", None) == EVENT_APPROVAL for ev in events)
    assert len(seen_prompts) == 1
    assert any(
        isinstance(part, ToolReturnPart)
        and part.tool_call_id == "def-call-1"
        and part.outcome == "interrupted"
        and part.answered_by is None
        and part.metadata == {SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True}
        for msg in seen_prompts[0]
        if isinstance(msg, ModelRequest)
        for part in msg.parts
    )
