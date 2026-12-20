"""Keep pending user input editable until the runtime reports actual delivery."""

from collections.abc import Callable
from uuid import uuid4

from textual.app import App
from textual.containers import VerticalScroll

from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.file_index import TurnPrompt
from py_agent.interfaces.tui.selection import TuiSessionState, build_run_request
from py_agent.interfaces.tui.slash_menu import apply_queue_command
from py_agent.interfaces.tui.widgets import UserMessageCard
from py_agent.protocol import AgentRuntime, SteerRequest, TurnPhase, release_steer, request_steer


async def submit_pending(
    runtime: AgentRuntime, state: TuiSessionState, item: tuple[TurnPrompt, str], *, followup: bool
) -> None:
    if followup or state.turn_state.phase != TurnPhase.RUNNING:
        state.queued_prompts.append(item)
        return
    request = build_run_request(state, item[0])
    key = uuid4().hex
    steer = SteerRequest(
        id=key,
        run_id=state.active_run_id,
        prompt=request.prompt,
        file_references=request.file_references,
    )
    state.steering[key] = item
    state.turn_state = request_steer(state.turn_state)
    try:
        accepted = await runtime.steer(request.thread_id, steer)
    except RuntimeError, OSError, ValueError:
        return
    if not accepted and key in state.steering:
        state.turn_state = release_steer(state.turn_state)
        state.queued_prompts.insert(state.missed_steers, state.steering.pop(key))
        state.missed_steers += 1


async def display_steer(
    state: TuiSessionState,
    transcript: VerticalScroll,
    receipt: SteerRequest,
    refresh: Callable[[], None],
) -> None:
    item = state.steering.pop(receipt.id, None)
    if item is not None:
        state.turn_state = release_steer(state.turn_state)
        refresh()
    await transcript.mount(UserMessageCard(item[1] if item else receipt.prompt or ""))


def handoff_steers(state: TuiSessionState) -> None:
    """At turn end, retry unclaimed instructions ahead of explicit follow-ups."""
    state.queued_prompts.extendleft(reversed(state.steering.values()))
    state.steering.clear()
    state.missed_steers = 0


async def withdraw(runtime: AgentRuntime, state: TuiSessionState) -> list[tuple[TurnPrompt, str]]:
    items = []
    for key in list(state.steering):
        cancel = SteerRequest(id=key, run_id=state.active_run_id, prompt=None)
        try:
            removed = await runtime.steer(state.turn_state.session_id, cancel)
        except RuntimeError, OSError:
            continue
        if removed and key in state.steering:
            state.turn_state = release_steer(state.turn_state)
            items.append(state.steering.pop(key))
    return items


async def queue_notice(runtime: AgentRuntime, state: TuiSessionState, *, clear: bool) -> str:
    if clear:
        state.missed_steers = 0
    prefix = ""
    if state.steering:
        if clear:
            removed = await withdraw(runtime, state)
            prefix = f"Withdrew {len(removed)} pending steering message(s).\n"
        else:
            prefix = "".join(f"Steering ∙ {text}\n" for _, text in state.steering.values())
    return prefix + apply_queue_command(state.queued_prompts, clear=clear)


def replace_composer_text(composer: Composer, text: str) -> None:
    """Replace the draft and park the cursor at its end, ready to keep typing."""
    composer.load_text(text)
    composer.move_cursor(composer.document.end)


def restore_queue_to_composer(app: App[str | None], state: TuiSessionState) -> int:
    """Move queued follow-up prompts back into the composer text area."""
    if len(state.queued_prompts) == 0:
        return 0
    items = [display for _prompt, display in state.queued_prompts]
    state.queued_prompts.clear()
    state.missed_steers = 0
    composer = app.query_one("#composer", Composer)
    existing = composer.text.strip()
    replace_composer_text(composer, "\n\n".join([*items, existing] if existing else items))
    return len(items)
