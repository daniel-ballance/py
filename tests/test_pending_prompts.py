"""Unit tests for PendingPrompt identity, in-place revision, queue selection, and steering."""

import asyncio
from collections import deque
from typing import Literal

import pytest
from pydantic_ai.models.test import TestModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui.input.file_index import FilePrompt
from py_agent.interfaces.tui.input.pending import PendingPrompt
from py_agent.interfaces.tui.input.slash_menu import apply_queue_command, format_queue_notice
from py_agent.interfaces.tui.input.steering import (
    handoff_steers,
    next_prompt,
    queue_notice,
    submit_pending,
    withdraw,
)
from py_agent.interfaces.tui.session.selection import create_session_state
from py_agent.protocol import SteerRequest, TurnPhase, start_turn


def test_pending_prompt_identity_and_plain_revision() -> None:
    first = PendingPrompt("same text", "same text")
    second = PendingPrompt("same text", "same text")

    assert first.id != second.id
    assert first != second
    assert first.claimed is False
    assert first.pair == ("same text", "same text")
    assert first.is_editable is True

    assert first.revise("   ") is False
    assert first.display == "same text"

    assert first.revise("  revised prompt  ") is True
    assert first.prompt == "revised prompt"
    assert first.display == "revised prompt"
    assert first.pair == ("revised prompt", "revised prompt")


def test_pending_prompt_revise_preserves_prefix_and_file_references() -> None:
    bang_prefix = "Shell output:\n$ echo hi\nhi\n\n"
    prompt = FilePrompt(f"{bang_prefix}check @src/a.py", ("src/a.py", "extra.md"))
    record = PendingPrompt(prompt, "check @src/a.py")

    assert record.is_editable is True
    assert record.revise("review @src/a.py carefully") is True
    assert isinstance(record.prompt, FilePrompt)
    assert record.prompt.references == ("src/a.py", "extra.md")
    assert str(record.prompt) == f"{bang_prefix}review @src/a.py carefully"

    assert record.revise("inspect @src/b.py and @src/c.py") is True
    assert isinstance(record.prompt, FilePrompt)
    assert record.prompt.references == ("src/b.py", "src/c.py", "extra.md")
    assert str(record.prompt) == f"{bang_prefix}inspect @src/b.py and @src/c.py"

    plain = PendingPrompt("hello", "hello")
    assert plain.revise("read @README.md") is True
    assert isinstance(plain.prompt, FilePrompt)
    assert plain.prompt.references == ("README.md",)

    assert plain.revise("plain again") is True
    assert plain.prompt == "plain again"
    assert plain.display == "plain again"


def test_pending_prompt_non_editable_generated_payloads() -> None:
    generated = PendingPrompt("Expanded skill instructions for audit", "/skill:audit")
    empty_display = PendingPrompt("body", "")

    assert generated.is_editable is False
    assert generated.revise("cannot overwrite") is False
    assert generated.prompt == "Expanded skill instructions for audit"
    assert generated.display == "/skill:audit"

    assert empty_display.is_editable is False
    assert empty_display.revise("cannot overwrite") is False


def test_session_state_followup_helpers_isolate_late_steers_and_identical_items() -> None:
    settings = PySettings()
    state = create_session_state(settings, "t-1")
    late_steer = PendingPrompt("urgent steer", "urgent steer")
    state.queued_prompts.append(late_steer)
    state.missed_steers = 1

    f1 = state.enqueue_prompt("repeat", "repeat")
    f2 = state.enqueue_prompt("repeat", "repeat")
    f3 = state.enqueue_prompt("repeat", "repeat")

    assert [item.id for item in state.late_steers()] == [late_steer.id]
    assert [item.id for item in state.editable_followups()] == [f1.id, f2.id, f3.id]
    assert state.find_followup(late_steer.id) is None
    assert state.find_followup(f2.id) is f2
    assert state.find_followup("missing") is None

    assert state.edit_followup(late_steer.id, "nope") is False
    assert state.edit_followup("missing", "nope") is False
    assert state.edit_followup(f2.id, "updated middle") is True
    assert [item.display for item in state.editable_followups()] == [
        "repeat",
        "updated middle",
        "repeat",
    ]

    assert state.remove_followup(late_steer.id) is None
    assert state.remove_followup("missing") is None
    assert state.remove_followup(f2.id) is f2
    assert state.missed_steers == 1
    assert [item.id for item in state.late_steers()] == [late_steer.id]
    assert [item.id for item in state.editable_followups()] == [f1.id, f3.id]


@pytest.mark.parametrize("mode", ["one-at-a-time", "all"])
def test_next_prompt_claims_records_and_respects_delivery_mode(
    mode: Literal["one-at-a-time", "all"],
) -> None:
    settings = PySettings(steering_mode=mode, follow_up_mode=mode)
    state = create_session_state(settings, "t-2")
    late = PendingPrompt("late steer", "late steer")
    state.queued_prompts.append(late)
    state.missed_steers = 1
    f1 = state.enqueue_prompt(FilePrompt("first @a.py", ("a.py",)), "first @a.py")
    f2 = state.enqueue_prompt(FilePrompt("second @b.py", ("b.py", "a.py")), "second @b.py")

    pair = next_prompt(state, settings)
    assert pair == ("late steer", "late steer")
    assert late.claimed is True
    assert f1.claimed is False
    assert f2.claimed is False
    assert state.missed_steers == 0

    prompt, display = next_prompt(state, settings)
    if mode == "one-at-a-time":
        assert f1.claimed is True
        assert f2.claimed is False
        assert display == "first @a.py"
        assert isinstance(prompt, FilePrompt)
        assert prompt.references == ("a.py",)
    else:
        assert f1.claimed is True
        assert f2.claimed is True
        assert display == "first @a.py\n\nsecond @b.py"
        assert isinstance(prompt, FilePrompt)
        assert prompt.references == ("a.py", "b.py")


async def test_handoff_withdraw_and_queue_notice_clear_race_safety(tmp_path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    runtime = LocalRuntime(settings, model=TestModel())
    state = create_session_state(settings, "t-3")
    state.turn_state = start_turn(state.turn_state)
    state.turn_state = state.turn_state.__class__(
        session_id=state.turn_state.session_id,
        phase=TurnPhase.RUNNING,
        completed_turns=0,
        pending_steers=0,
    )

    steer_calls: list[SteerRequest] = []

    async def fake_steer(thread_id: str, request: SteerRequest) -> bool:
        steer_calls.append(request)
        return True

    runtime.steer = fake_steer

    await submit_pending(runtime, state, ("live steer", "live steer"), followup=False)
    await submit_pending(runtime, state, ("queued one", "queued one"), followup=True)
    queued_record = state.editable_followups()[0]
    assert len(steer_calls) == 1

    inspect_text = await queue_notice(runtime, state, clear=False)
    assert "Steering · live steer" in inspect_text
    assert "1. queued one" in inspect_text
    assert format_queue_notice(deque()) == "Follow-up queue is empty."

    withdrawn = await withdraw(runtime, state)
    assert [item.display for item in withdrawn] == ["live steer"]
    assert state.editable_followups() == [queued_record]

    await submit_pending(runtime, state, ("handed steer", "handed steer"), followup=False)
    handoff_steers(state)
    assert len(state.steering) == 0
    assert [item.display for item in state.late_steers()] == ["handed steer"]
    assert state.editable_followups() == [queued_record]

    await submit_pending(runtime, state, ("clearable steer", "clearable steer"), followup=False)
    cleared_text = await queue_notice(runtime, state, clear=True)
    assert "Withdrew 1 pending steering message(s)." in cleared_text
    assert "Cleared 2 queued follow-up prompt(s)." in cleared_text
    assert state.missed_steers == 0
    assert len(state.queued_prompts) == 0
    assert queued_record.claimed is False
    assert apply_queue_command(deque(), clear=False) == "Follow-up queue is empty."
    await asyncio.sleep(0)
