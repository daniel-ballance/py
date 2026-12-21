"""The current session retains its counters and pending shell context on /resume."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai.models.function import FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import Composer
from py_agent.protocol import TurnState, finish_turn, start_turn, switch_session


def test_same_session_preserves_usage() -> None:
    state = finish_turn(start_turn(TurnState("one")), input_delta=10, output_delta=20)
    assert switch_session(state, " one ") == state, "same-session resume lost usage"
    assert switch_session(state, "two") == TurnState("two")


@pytest.mark.tui
async def test_resume_active_thread_keeps_turn_and_pending_context(tmp_path: Path) -> None:
    received = []

    async def stream(messages, info) -> AsyncIterator[str]:
        received.append(str(messages[-1]))
        yield "done"

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream))
    app = PyApp(runtime, settings, thread_id="one")
    async with app.run_test() as pilot:
        composer = app.query_one(Composer)
        composer.load_text("first")
        await pilot.press("enter")
        assert app._active_task is not None
        await app._active_task
        state = app._state.turn_state
        assert state.completed_turns == 1
        composer.load_text("!echo pending-output")
        await pilot.press("enter")
        await app._bang.wait_all()
        await app._handle_slash_command("/resume one")
        assert app._state.turn_state == state
        composer.load_text("second")
        await pilot.press("enter")
        assert app._active_task is not None
        await app._active_task
        assert "pending-output" in received[-1]
        assert app._state.turn_state.completed_turns == 2
