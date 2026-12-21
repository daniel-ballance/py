"""Tests for branching session trees (/fork, /tree, HTTP fork) and mid-run follow-up queuing."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import TextMessageContentEvent
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from textual.widgets import Tree

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp, SessionTreeModal
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    Composer,
    StatusBar,
    SystemNoticeCard,
    UserMessageCard,
)
from py_agent.protocol import RunRequest


@pytest.mark.integration
async def test_fork_session_preserves_parent_lineage_and_isolates_branches(
    tmp_path: Path,
) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield f"msgs={len(messages)}"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "fork.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    http_app = create_http_app(runtime)

    async with runtime:
        remote = RemoteHttpRuntime(
            "http://testserver", transport=httpx2.ASGITransport(app=http_app)
        )
        async with remote:
            root_id = await remote.new_session()
            with pytest.raises(LookupError):
                await remote.fork_session(root_id)

            root_events = [
                ev async for ev in remote.run_stream(RunRequest(thread_id=root_id, prompt="root"))
            ]
            assert (
                "".join(ev.delta for ev in root_events if isinstance(ev, TextMessageContentEvent))
                == "msgs=1"
            )

            forked = await remote.fork_session(root_id, label="experiment-a")
            assert forked.parent_thread_id == root_id
            assert forked.label == "experiment-a"
            assert forked.message_count == 2

            fork_events = [
                ev
                async for ev in remote.run_stream(
                    RunRequest(thread_id=forked.thread_id, prompt="branch step")
                )
            ]
            assert (
                "".join(ev.delta for ev in fork_events if isinstance(ev, TextMessageContentEvent))
                == "msgs=3"
            )

            root_turn2 = [
                ev
                async for ev in remote.run_stream(
                    RunRequest(thread_id=root_id, prompt="root step 2")
                )
            ]
            assert (
                "".join(ev.delta for ev in root_turn2 if isinstance(ev, TextMessageContentEvent))
                == "msgs=3"
            )

            sessions = {item.thread_id: item for item in await remote.list_sessions()}
            assert sessions[forked.thread_id].parent_thread_id == root_id
            assert sessions[forked.thread_id].label == "experiment-a"
            assert sessions[root_id].parent_thread_id is None
            assert sessions[root_id].latest_prompt == "root step 2"
            assert sessions[forked.thread_id].latest_prompt == "branch step"
            assert sessions[root_id].preview == sessions[forked.thread_id].preview == "root"


@pytest.mark.tui
async def test_tui_fork_and_interactive_session_tree_modal(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield f"Reply at depth {len(messages)}"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "tree-tui.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(110, 34)) as pilot:
        root_thread = app._turn_state.session_id
        composer = app.query_one("#composer", Composer)

        composer.load_text("Root prompt")
        await pilot.press("enter")
        await pilot.pause()
        if app._active_task is not None:
            await app._active_task
        await pilot.pause()

        composer.load_text("/fork alt-approach")
        await pilot.press("enter")
        await pilot.pause()
        fork_thread = app._turn_state.session_id
        assert fork_thread != root_thread
        assert len(list(app.query(UserMessageCard))) == 1
        assert len(list(app.query(AssistantMessageView))) == 1

        composer.load_text("/tree")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, SessionTreeModal)
        tree_widget = app.screen.query_one("#session-tree", Tree)
        assert len(tree_widget.root.children) == 1
        root_node = tree_widget.root.children[0]
        assert root_node.data == root_thread
        assert len(root_node.children) == 1
        assert root_node.children[0].data == fork_thread

        assert tree_widget.cursor_node is root_node.children[0]
        assert "Root prompt" in str(root_node.label)
        await pilot.press("up", "enter")
        await pilot.pause()
        assert app._turn_state.session_id == root_thread


@pytest.mark.tui
async def test_tui_queues_mid_run_follow_up_and_drains_automatically(tmp_path: Path) -> None:
    gate = asyncio.Event()
    turn_started = asyncio.Event()
    seen_prompts: list[str] = []

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        last = messages[-1].parts[0]
        if hasattr(last, "content") and isinstance(last.content, str):
            seen_prompts.append(last.content)
        if len(seen_prompts) == 1:
            turn_started.set()
            await gate.wait()
            yield "First finished."
            return
        yield "Second finished."

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "queue.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(110, 34)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("First task")
        await pilot.press("enter")
        async with asyncio.timeout(5.0):
            await turn_started.wait()

        composer.load_text("Queued follow-up")
        await pilot.press("alt+enter")
        await pilot.pause()
        assert len(app._queued_prompts) == 1
        assert "queued:1" in str(app.query_one("#status-bar", StatusBar).render())

        composer.load_text("/queue")
        await pilot.press("enter")
        await pilot.pause()
        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("Queued follow-up" in text for text in notices)

        gate.set()
        if app._active_task is not None:
            await app._active_task
        await pilot.pause()
        if app._active_task is not None:
            await app._active_task
        await pilot.pause()

        assert seen_prompts == ["First task", "Queued follow-up"]
        assert len(app._queued_prompts) == 0
        outputs = [view.full_text for view in app.query(AssistantMessageView)]
        assert outputs == ["First finished.", "Second finished."]


@pytest.mark.tui
async def test_escape_restores_queued_prompt_with_cursor_at_the_end(tmp_path: Path) -> None:
    turn_started = asyncio.Event()

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        turn_started.set()
        await asyncio.sleep(30)
        yield "never"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "restore.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = PyApp(runtime, settings)

    async with app.run_test(size=(110, 34)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("First task")
        await pilot.press("enter")
        async with asyncio.timeout(5.0):
            await turn_started.wait()
        composer.load_text("Queued follow-up")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("escape")
        if app._active_task is not None:
            await asyncio.wait_for(app._active_task, timeout=5)
        await pilot.pause()

        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert "Restored 1 queued prompt to the editor" in notices
        assert composer.text == "Queued follow-up"
        assert composer.cursor_location == composer.document.end


@pytest.mark.tui
async def test_external_editor_draft_lands_with_cursor_at_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_editor(_app: object, text: str) -> str:
        return f"{text} edited\n"

    monkeypatch.setattr("py_agent.interfaces.tui.app.edit_text_in_external_editor", fake_editor)
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "editor.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=_unused_stream))
    app = PyApp(runtime, settings)
    async with app.run_test(size=(110, 34)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.load_text("draft")
        composer.move_cursor((0, 0))
        await pilot.press("ctrl+g")
        await pilot.pause()
        await pilot.pause()
        assert composer.text == "draft edited"
        assert composer.cursor_location == composer.document.end


async def _unused_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "unused"
