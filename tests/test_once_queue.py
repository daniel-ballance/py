"""Queueing, compatible-prefix merging, steering, Alt+Up dequeue, and Esc cancel tests."""

from pathlib import Path
from typing import Literal

import pytest
from pydantic_ai.models.test import TestModel as LocalModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.indicators import PendingQueueStrip
from py_agent.interfaces.tui.input import steering
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.file_index import FilePrompt
from py_agent.interfaces.tui.input.pending import PendingPrompt
from py_agent.interfaces.tui.session.selection import (
    build_run_request,
    clear_once,
    create_session_state,
)
from py_agent.interfaces.tui.session.turn_choice import (
    BoundPrompt,
    TurnChoice,
    format_queue_preview_items,
)
from py_agent.protocol import SteerRequest, TurnPhase, start_turn


def _state(
    tmp_path: Path,
    *,
    steering_mode: Literal["one-at-a-time", "all"] = "all",
    follow_up_mode: Literal["one-at-a-time", "all"] = "all",
):
    settings = PySettings(
        workspace=tmp_path,
        model="probe:daily",
        reasoning_effort="medium",
        steering_mode=steering_mode,
        follow_up_mode=follow_up_mode,
        enabled_plugins=(),
    )
    return settings, create_session_state(settings, "t-once")


def test_next_prompt_compatible_prefix_merging_and_legacy_compat(tmp_path: Path) -> None:
    settings, state = _state(tmp_path)
    once_a = TurnChoice("probe:review", "high", fast_mode=True, use_once=True)
    once_b = TurnChoice("probe:review", "low", fast_mode=True, use_once=True)
    once_c = TurnChoice("probe:review", "low", fast_mode=False, use_once=True)
    default_d = TurnChoice("probe:daily", "medium", fast_mode=None, use_once=False)

    state.queued_prompts.extend(
        [
            PendingPrompt(FilePrompt("first @a", ("a.py",)), "first @a", choice=once_a),
            PendingPrompt(FilePrompt("second @b", ("b.py", "a.py")), "second @b", choice=once_a),
            PendingPrompt("third", "third", choice=once_b),
            PendingPrompt("fourth", "fourth", choice=once_c),
            PendingPrompt("fifth", "fifth", choice=default_d),
        ]
    )

    p1, d1 = steering.next_prompt(state, settings)
    assert isinstance(p1, BoundPrompt)
    assert p1.choice == once_a
    assert p1.prompt == FilePrompt("first @a\n\nsecond @b", ("a.py", "b.py"))
    assert d1 == "first @a\n\nsecond @b"

    p2, d2 = steering.next_prompt(state, settings)
    assert isinstance(p2, BoundPrompt)
    assert p2.choice == once_b
    assert p2.prompt == "third"
    assert d2 == "third"

    p3, _ = steering.next_prompt(state, settings)
    assert isinstance(p3, BoundPrompt)
    assert p3.choice == once_c

    p4, _ = steering.next_prompt(state, settings)
    assert isinstance(p4, BoundPrompt)
    assert p4.choice == default_d
    assert len(state.queued_prompts) == 0

    state.queued_prompts.extend(
        [
            PendingPrompt("late-1", "late-1", choice=once_a),
            PendingPrompt("late-2", "late-2", choice=once_b),
            PendingPrompt("raw-1", "raw-1"),
            PendingPrompt("raw-2", "raw-2"),
        ]
    )
    state.missed_steers = 2
    s1, _ = steering.next_prompt(state, settings)
    assert isinstance(s1, BoundPrompt)
    assert s1.choice == once_a
    assert state.missed_steers == 1
    s2, _ = steering.next_prompt(state, settings)
    assert isinstance(s2, BoundPrompt)
    assert s2.choice == once_b
    assert state.missed_steers == 0
    assert steering.next_prompt(state, settings) == ("raw-1\n\nraw-2", "raw-1\n\nraw-2")


def test_format_queue_preview_badges_and_build_run_request_purity(tmp_path: Path) -> None:
    _settings, state = _state(tmp_path)
    once = TurnChoice("probe:review", "high", fast_mode=True, use_once=True)
    state.pending_once = once
    bound = BoundPrompt("review patch", once)
    preview = format_queue_preview_items(
        [(bound, "review patch"), (bound, "  "), ("plain", "plain")]
    )
    assert preview[0][1] == "[once: review · high · Fast*] review patch"
    assert preview[1][1] == "[once: review · high · Fast*] review patch"
    assert preview[2][1] == "plain"

    state.prompt_hooks = (lambda text: f"HOOK:{text}",)
    req = build_run_request(state, bound)
    assert req.prompt == "HOOK:review patch"
    assert req.model_override == "probe:review"
    assert req.reasoning_effort == "high"
    assert req.fast_mode is True
    assert req.context_window is None
    assert state.pending_once == once

    state.model = "probe:other"
    req_after_switch = build_run_request(state, bound)
    assert req_after_switch.model_override == "probe:review"


async def test_live_steer_leaves_pending_once_and_requeued_steers_inherit_active_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, state = _state(tmp_path)
    running_choice = TurnChoice("probe:review", "high", fast_mode=True, use_once=True)
    draft_once = TurnChoice("probe:other", "low", fast_mode=False, use_once=True)
    state.turn_state = start_turn(state.turn_state)
    state.active_choice = running_choice
    state.active_run_id = "run-1"
    state.pending_once = draft_once

    sent: list[SteerRequest] = []
    accept_flag = True
    runtime = LocalRuntime(settings, model=LocalModel())

    async def fake_steer(thread_id: str, request: SteerRequest) -> bool:
        _ = thread_id
        sent.append(request)
        return accept_flag

    monkeypatch.setattr(runtime, "steer", fake_steer)
    await steering.submit_pending(runtime, state, ("nudge 1", "nudge 1"), followup=False)
    assert state.pending_once == draft_once
    assert len(sent) == 1
    assert sent[0].prompt == "nudge 1"
    assert len(state.steering) == 1

    accept_flag = False
    await steering.submit_pending(
        runtime, state, ("bridge rejected", "bridge rejected"), followup=False
    )
    assert state.pending_once == draft_once
    assert state.missed_steers == 1
    requeued = state.queued_prompts[0]
    assert requeued.display == "bridge rejected"
    assert requeued.choice == running_choice

    steering.handoff_steers(state)
    assert len(state.steering) == 0
    assert state.missed_steers == 2
    handed = state.queued_prompts[1]
    assert handed.display == "nudge 1"
    assert handed.choice == running_choice


@pytest.mark.tui
async def test_alt_up_dequeue_restages_homogeneous_and_guards_mixed_or_draft(
    tmp_path: Path,
) -> None:
    settings = PySettings(workspace=tmp_path, model="probe:daily", enabled_plugins=())
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    once_a = TurnChoice("probe:review", "high", use_once=True)
    once_b = TurnChoice("probe:other", "low", use_once=True)
    default_c = TurnChoice("probe:daily", "medium", use_once=False)
    notices: list[str] = []

    async with app.run_test(size=(90, 28)) as pilot:
        composer = app.query_one("#composer", Composer)

        app._state.queued_prompts.extend(
            [
                PendingPrompt("p1", "p1", choice=once_a),
                PendingPrompt("p2", "p2", choice=once_a),
            ]
        )
        restored = steering.restore_queue_to_composer(app, app._state, append_notice=notices.append)
        assert restored == 2
        assert composer.text == "p1\n\np2"
        assert app._state.pending_once == once_a
        assert len(app._state.queued_prompts) == 0

        app._state.queued_prompts.append(PendingPrompt("blocked", "blocked", choice=once_b))
        assert (
            steering.restore_queue_to_composer(app, app._state, append_notice=notices.append) == 0
        )
        assert len(app._state.queued_prompts) == 1
        assert any("Clear or send" in n for n in notices)

        composer.clear_input()
        assert (
            steering.restore_queue_to_composer(app, app._state, append_notice=notices.append) == 0
        )
        assert len(app._state.queued_prompts) == 1

        clear_once(app._state)
        app._state.queued_prompts.append(PendingPrompt("ordinary", "ordinary", choice=default_c))
        restored = steering.restore_queue_to_composer(app, app._state, append_notice=notices.append)
        assert restored == 1
        assert composer.text == "blocked"
        assert app._state.pending_once == once_b
        assert len(app._state.queued_prompts) == 1
        assert any("different turn settings" in n for n in notices)

        composer.clear_input()
        notices.clear()
        assert (
            steering.restore_queue_to_composer(app, app._state, append_notice=notices.append) == 0
        )
        assert composer.text == ""
        assert app._state.pending_once == once_b
        assert len(app._state.queued_prompts) == 1
        assert app._state.queued_prompts[0].display == "ordinary"
        assert any("Clear or send" in n for n in notices)

        clear_once(app._state)
        app._state.queued_prompts.append(PendingPrompt("tail-once", "tail-once", choice=once_a))
        restored = steering.restore_queue_to_composer(app, app._state, append_notice=notices.append)
        assert restored == 1
        assert composer.text == "ordinary"
        assert app._state.pending_once is None
        assert len(app._state.queued_prompts) == 1
        assert any("one-prompt override settings" in n for n in notices)

        app._refresh_status()
        await pilot.pause()
        qstrip = app.query_one("#pending-queue-strip", PendingQueueStrip)
        assert qstrip.display
        assert "[once: review · high]" in str(qstrip.content)


@pytest.mark.tui
async def test_esc_cancel_discards_once_and_cancelling_submission_captures_own_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PySettings(workspace=tmp_path, model="probe:daily", enabled_plugins=())
    app = PyApp(LocalRuntime(settings, model=LocalModel()), settings)
    once_a = TurnChoice("probe:review", "high", use_once=True)
    once_b = TurnChoice("probe:other", "low", use_once=True)

    async with app.run_test(size=(90, 28)) as pilot:
        app._state.turn_state = start_turn(app._state.turn_state)
        app._state.active_choice = once_a
        app._state.pending_once = once_a
        app._state.queued_prompts.append(PendingPrompt("queued one", "queued one", choice=once_a))
        monkeypatch.setattr(app.runtime, "cancel", lambda _tid: True)

        await pilot.press("escape")
        await pilot.pause()
        assert app._state.turn_state.phase == TurnPhase.CANCELLING
        assert app._state.pending_once is None
        assert app.query_one("#composer", Composer).text == "queued one"
        assert len(app._state.queued_prompts) == 0

        app._state.pending_once = once_b
        await app._start_prompt_turn("during cancelling", display_text="during cancelling")
        await pilot.pause()
        assert app._state.pending_once is None
        assert len(app._state.queued_prompts) == 1
        queued = app._state.queued_prompts[0]
        assert queued.display == "during cancelling"
        assert queued.choice == once_b
