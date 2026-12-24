"""Keep pending user input editable until the runtime reports actual delivery."""

from collections.abc import Callable

from textual.app import App
from textual.containers import VerticalScroll

from py_agent.config import PySettings
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.file_index import FilePrompt, TurnPrompt, prompt_images
from py_agent.interfaces.tui.input.pending import PendingPrompt
from py_agent.interfaces.tui.input.slash_menu import apply_queue_command
from py_agent.interfaces.tui.session.selection import (
    TuiSessionState,
    prepare_prompt_text,
    take_choice,
)
from py_agent.interfaces.tui.session.turn_choice import (
    BoundPrompt,
    QueueItem,
    SubmittedPrompt,
    TurnChoice,
    choice_compatibility_key,
    is_use_once_choice,
    unwrap_prompt,
)
from py_agent.interfaces.tui.transcript.widgets import UserMessageCard
from py_agent.protocol import (
    AgentRuntime,
    SteerRequest,
    TurnPhase,
    delivery_count,
    release_steer,
    request_steer,
)


async def submit_pending(
    runtime: AgentRuntime, state: TuiSessionState, item: QueueItem, *, followup: bool
) -> None:
    prompt, display = item
    inner = unwrap_prompt(prompt)
    if followup or state.turn_state.phase != TurnPhase.RUNNING:
        choice = prompt.choice if isinstance(prompt, BoundPrompt) else take_choice(state)
        state.queued_prompts.append(PendingPrompt(inner, display, choice=choice))
        return
    record = PendingPrompt(inner, display)
    final_prompt, refs = prepare_prompt_text(state, inner)
    steer = SteerRequest(
        id=record.id,
        run_id=state.active_run_id,
        prompt=final_prompt,
        file_references=refs,
    )
    state.steering[record.id] = record
    state.turn_state = request_steer(state.turn_state)
    try:
        accepted = await runtime.steer(state.turn_state.session_id, steer)
    except RuntimeError, OSError, ValueError:
        return
    if not accepted and record.id in state.steering:
        state.turn_state = release_steer(state.turn_state)
        requeued = state.steering.pop(record.id)
        requeued.choice = state.active_choice
        state.queued_prompts.insert(state.missed_steers, requeued)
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
    await transcript.mount(UserMessageCard(item.display if item else receipt.prompt or ""))


def handoff_steers(state: TuiSessionState) -> None:
    """At turn end, retry unclaimed instructions ahead of explicit follow-ups."""
    for record in state.steering.values():
        record.choice = state.active_choice
        state.queued_prompts.insert(state.missed_steers, record)
        state.missed_steers += 1
    state.steering.clear()


def next_prompt(state: TuiSessionState, settings: PySettings) -> QueueItem:
    """Retry late steering separately before consuming the follow-up queue."""
    late = state.missed_steers
    mode = settings.steering_mode if late else settings.follow_up_mode
    size = delivery_count(late or len(state.queued_prompts), together=mode == "all")
    first_key = choice_compatibility_key(state.queued_prompts[0].choice)
    consumed = 1
    while (
        consumed < size
        and choice_compatibility_key(state.queued_prompts[consumed].choice) == first_key
    ):
        consumed += 1
    if late:
        state.missed_steers -= min(late, consumed)
    items = [state.queued_prompts.popleft() for _ in range(consumed)]
    for record in items:
        record.claimed = True
    if consumed == 1:
        return items[0].submitted
    text = "\n\n".join(str(record.prompt) for record in items)
    paths = tuple(
        dict.fromkeys(
            path
            for record in items
            if isinstance(record.prompt, FilePrompt)
            for path in record.prompt.references
        )
    )
    images = tuple(image for record in items for image in prompt_images(record.prompt))
    merged: TurnPrompt = FilePrompt(text, paths, images) if paths or images else text
    first_choice = items[0].choice
    result_prompt: SubmittedPrompt = (
        BoundPrompt(merged, first_choice) if first_choice is not None else merged
    )
    return result_prompt, "\n\n".join(record.display for record in items)


async def withdraw(runtime: AgentRuntime, state: TuiSessionState) -> list[PendingPrompt]:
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
    prefix = ""
    if state.steering:
        if clear:
            removed = await withdraw(runtime, state)
            prefix = f"Withdrew {len(removed)} pending steering message(s).\n"
        else:
            prefix = "".join(f"Steering · {item.display}\n" for item in state.steering.values())
    if clear:
        state.missed_steers = 0
    return prefix + apply_queue_command(state.queued_prompts, clear=clear)


def replace_composer_text(composer: Composer, text: str) -> None:
    """Replace the draft and park the cursor at its end, ready to keep typing."""
    composer.load_text(text)
    composer.move_cursor(composer.document.end)


def _restore_once_group(
    composer: Composer,
    state: TuiSessionState,
    first_choice: TurnChoice,
    append_notice: Callable[[str], None] | None,
) -> int:
    existing = composer.text
    pending = state.pending_once
    blocked = bool(existing.strip()) or (
        pending is not None and pending.compatibility_key() != first_choice.compatibility_key()
    )
    if blocked:
        if append_notice is not None:
            append_notice(
                "Clear or send the current draft before editing a queued one-prompt override."
            )
        return 0
    key = first_choice.compatibility_key()
    popped: list[str] = []
    while state.queued_prompts and choice_compatibility_key(state.queued_prompts[0].choice) == key:
        item = state.queued_prompts.popleft()
        composer.images.extend(prompt_images(item.prompt))
        popped.append(item.display)
    state.missed_steers = max(0, state.missed_steers - len(popped))
    state.pending_once = first_choice
    replace_composer_text(composer, "\n\n".join(popped))
    if state.queued_prompts and append_notice is not None:
        rem = len(state.queued_prompts)
        noun = "prompt" if rem == 1 else "prompts"
        append_notice(f"Left {rem} queued {noun} with different turn settings.")
    return len(popped)


def _restore_ordinary_group(
    composer: Composer,
    state: TuiSessionState,
    append_notice: Callable[[str], None] | None,
) -> int:
    if state.pending_once is not None:
        if append_notice is not None:
            append_notice(
                "Clear or send the current draft before editing a queued one-prompt override."
            )
        return 0
    popped: list[str] = []
    while state.queued_prompts and not is_use_once_choice(state.queued_prompts[0].choice):
        item = state.queued_prompts.popleft()
        composer.images.extend(prompt_images(item.prompt))
        popped.append(item.display)
    state.missed_steers = max(0, state.missed_steers - len(popped))
    existing = composer.text
    replace_composer_text(composer, "\n\n".join([*popped, existing] if existing else popped))
    if state.queued_prompts and append_notice is not None:
        rem = len(state.queued_prompts)
        noun = "prompt" if rem == 1 else "prompts"
        append_notice(f"Left {rem} queued {noun} with one-prompt override settings.")
    return len(popped)


def restore_queue_to_composer(
    app: App[str | None],
    state: TuiSessionState,
    *,
    discard_once: bool = False,
    append_notice: Callable[[str], None] | None = None,
) -> int:
    """Move queued follow-up prompts back into the composer text area."""
    if len(state.queued_prompts) == 0:
        return 0
    composer = app.query_one("#composer", Composer)
    if discard_once:
        items = [item.display for item in state.queued_prompts]
        composer.images.extend(
            image for item in state.queued_prompts for image in prompt_images(item.prompt)
        )
        state.queued_prompts.clear()
        state.missed_steers = 0
        existing = composer.text
        replace_composer_text(composer, "\n\n".join([*items, existing] if existing else items))
        return len(items)
    head_choice = state.queued_prompts[0].choice
    if head_choice is not None and head_choice.use_once:
        return _restore_once_group(composer, state, head_choice, append_notice)
    return _restore_ordinary_group(composer, state, append_notice)


async def dequeue_to_composer(
    app: App[str | None],
    runtime: AgentRuntime,
    state: TuiSessionState,
    *,
    append_notice: Callable[[str], None] | None = None,
) -> int:
    """Withdraw live steers and restore the leading compatible queued group to the composer."""
    items = await withdraw(runtime, state)
    state.queued_prompts.extendleft(reversed(items))
    return restore_queue_to_composer(app, state, append_notice=append_notice)
