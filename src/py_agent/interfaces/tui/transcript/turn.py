"""Streaming AG-UI turn execution, event context isolation, and tool-card settlement."""

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from uuid import uuid4

from ag_ui.core import ActivitySnapshotEvent, BaseEvent
from textual.containers import VerticalScroll
from textual.widget import Widget

from py_agent.config.providers import canonical_model_spec
from py_agent.interfaces.tui.chrome.indicators import WorkingIndicator
from py_agent.interfaces.tui.input.steering import display_steer, handoff_steers
from py_agent.interfaces.tui.prompts.questions import interactive_events
from py_agent.interfaces.tui.session.selection import (
    TuiSessionState,
    build_run_request,
    session_choice,
)
from py_agent.interfaces.tui.session.turn_choice import (
    SubmittedPrompt,
    TurnChoice,
    choice_for_prompt,
)
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.protocol import (
    ACTIVITY_CONTEXT_USAGE,
    AgentRuntime,
    ReloadRequest,
    TurnPhase,
    finish_turn,
)

INTERRUPTED_NOTICE = "Interrupted"


@dataclass(slots=True)
class TurnRunner:
    """Host dependencies required to execute one streaming AG-UI turn."""

    runtime: AgentRuntime
    state: TuiSessionState
    stream: TranscriptStreamController
    indicator: WorkingIndicator
    append_notice: Callable[[str], None]
    append_error: Callable[[str], None]
    refresh_status: Callable[[], None]
    drain_queue: Callable[[], object]
    handle_reload: Callable[[ReloadRequest], None]


def settle_unfinished_tool_cards(transcript: Widget) -> None:
    """Stop the clock on calls a cancelled or failed turn never got a result for."""
    for card in transcript.query(ToolCallCard):
        settled = not card.classes.isdisjoint({"tool-done", "tool-error", "tool-neutral"})
        if not settled and not card.tool_call_id.startswith("bang-"):
            card.set_result("", outcome="interrupted")


async def _filter_turn_events(
    events: AsyncIterator[BaseEvent],
    *,
    state: TuiSessionState,
    choice: TurnChoice,
) -> AsyncIterator[BaseEvent]:
    submitted = canonical_model_spec(choice.spec)
    async for event in events:
        if (
            isinstance(event, ActivitySnapshotEvent)
            and event.activity_type == ACTIVITY_CONTEXT_USAGE
            and (choice.use_once or canonical_model_spec(state.model) != submitted)
        ):
            continue
        yield event


async def _finalize_turn(
    runner: TurnRunner,
    transcript: VerticalScroll,
    *,
    was_cancelled: bool,
    failed: bool,
) -> None:
    await runner.stream.finalize()
    settle_unfinished_tool_cards(transcript)
    st = runner.state
    cancelled = was_cancelled or st.turn_state.phase == TurnPhase.CANCELLING
    if cancelled:
        runner.append_notice(INTERRUPTED_NOTICE)
    handoff_steers(st)
    st.active_choice = st.active_run_id = None
    if st.turn_state.is_active:
        st.turn_state = finish_turn(
            st.turn_state,
            input_delta=runner.stream.input_tokens,
            output_delta=runner.stream.output_tokens,
        )
    runner.refresh_status()
    pending_reload = runner.stream.pending_reload if not cancelled and not failed else None
    if pending_reload is not None:
        runner.handle_reload(pending_reload)
    elif not cancelled and not failed and len(st.queued_prompts) > 0:
        runner.drain_queue()


async def execute_turn(
    runner: TurnRunner, transcript: VerticalScroll, prompt: SubmittedPrompt
) -> None:
    """Execute one streaming turn and finalize TurnState, reload handoff, and queue draining."""
    st = runner.state
    choice = choice_for_prompt(prompt, session_choice(st))
    runner.stream.reset()
    runner.indicator.start("Working")
    st.active_choice = choice
    submitted = canonical_model_spec(choice.spec)

    def refresh_usage() -> None:
        stream = runner.stream
        if not choice.use_once and canonical_model_spec(st.model) != submitted:
            stream.context_percent = stream.context_fraction = None
            selected = st.selected
            stream.context_window_tokens = selected.context_window if selected else None
        runner.refresh_status()

    was_cancelled, failed = False, False
    try:
        request = build_run_request(st, prompt)
        request.run_id = st.active_run_id = uuid4().hex
        events = _filter_turn_events(
            interactive_events(runner.runtime, request, transcript, runner.indicator.set_phase),
            state=st,
            choice=choice,
        )
        await runner.stream.consume_turn(
            events,
            transcript,
            on_context_change=refresh_usage,
            on_steer=lambda receipt: display_steer(st, transcript, receipt, runner.refresh_status),
            on_phase_change=runner.indicator.set_phase,
        )
    except asyncio.CancelledError:
        was_cancelled = True
    except (RuntimeError, OSError, ValueError, LookupError) as exc:
        failed = True
        runner.append_error(f"Run failed: {exc}")
    finally:
        runner.indicator.stop()
        try:
            if transcript.is_attached:
                await _finalize_turn(runner, transcript, was_cancelled=was_cancelled, failed=failed)
        finally:
            st.active_choice = st.active_run_id = None
