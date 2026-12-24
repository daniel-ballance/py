"""Busy-session checkpoint lookup, modal confirmation, draft restoration, and fork handoff."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from textual.app import App

from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.file_index import prompt_images
from py_agent.interfaces.tui.input.pending import PendingPrompt as QueuedPrompt
from py_agent.interfaces.tui.input.steering import replace_composer_text
from py_agent.interfaces.tui.modals.busy_modal import BusyDecision, BusySessionModal
from py_agent.interfaces.tui.session.commands import CommandAction
from py_agent.interfaces.tui.session.history_commands import (
    BusyCompaction,
    compact_forked_thread,
    format_fork_notice,
)
from py_agent.interfaces.tui.session.selection import TuiSessionState
from py_agent.interfaces.tui.session.turn_choice import BoundPrompt, SubmittedPrompt, unwrap_prompt
from py_agent.protocol import (
    AgentRuntime,
    CheckpointRef,
    ConcurrentRunError,
    ForkResult,
    SessionCheckpoints,
)

NO_CHECKPOINT_NOTICE = "Session is busy. No settled checkpoint is available to fork yet."
STAYED_NOTICE = "Stayed on busy session."


@dataclass(frozen=True, slots=True)
class PendingPrompt:
    """Prepared user prompt held across a non-blocking busy-session decision."""

    thread_id: str
    prompt: SubmittedPrompt
    display_text: str
    raw_draft: str
    queued: tuple[QueuedPrompt, ...] = ()


@dataclass(slots=True)
class BusyHost:
    """Host callbacks used by BusySessionController without holding any DB locks."""

    app: App[str | None]
    get_runtime: Callable[[], AgentRuntime]
    state: TuiSessionState
    is_submitting: Callable[[], bool]
    append_notice: Callable[[str], None]
    append_error: Callable[[str], None]
    refresh_status: Callable[[], None]
    apply_action: Callable[[CommandAction], Awaitable[None]]
    submit_prepared: Callable[[SubmittedPrompt, str, str], Awaitable[None]]


async def resolve_busy_checkpoint(
    runtime: AgentRuntime, thread_id: str
) -> tuple[bool, CheckpointRef | None]:
    """Return whether thread_id has a settled checkpoint and its pinned reference when available."""
    if isinstance(runtime.catalog, SessionCheckpoints):
        checkpoint = await runtime.catalog.latest_checkpoint(thread_id)
        return checkpoint is not None, checkpoint
    sessions = await runtime.list_sessions()
    has_settled = any(item.thread_id == thread_id and item.run_count > 0 for item in sessions)
    return has_settled, None


async def fork_busy_checkpoint(
    runtime: AgentRuntime, thread_id: str, checkpoint: CheckpointRef | None
) -> ForkResult:
    """Fork the exact pinned checkpoint when supported, otherwise fall back to fork_session."""
    if checkpoint is not None and isinstance(runtime.catalog, SessionCheckpoints):
        return await runtime.catalog.fork_checkpoint(thread_id, checkpoint)
    return await runtime.fork_session(thread_id)


def restore_pending_submission(
    app: App[str | None],
    state: TuiSessionState,
    raw_draft: str,
    *,
    prompt: SubmittedPrompt | None = None,
    queued: Sequence[QueuedPrompt] = (),
) -> None:
    """Restore draft text, admission-queued items, and eligible one-prompt override."""
    composer = app.query_one("#composer", Composer)
    existing = composer.text
    restored_parts = [
        text for text in (raw_draft, *(item.display for item in queued)) if len(text) > 0
    ]
    if len(restored_parts) > 0:
        merged = "\n\n".join((*restored_parts, existing) if len(existing) > 0 else restored_parts)
        if prompt is not None:
            composer.images.extend(prompt_images(unwrap_prompt(prompt)))
        composer.images.extend(image for item in queued for image in prompt_images(item.prompt))
        replace_composer_text(composer, merged)
    if (
        len(existing) == 0
        and len(queued) == 0
        and len(raw_draft) > 0
        and isinstance(prompt, BoundPrompt)
        and prompt.choice.use_once
        and state.pending_once is None
    ):
        state.pending_once = prompt.choice
    composer.focus()


class BusySessionController:
    """Coordinate non-blocking busy-session fork prompts for both turns and /compact."""

    def __init__(self, host: BusyHost) -> None:
        self._host = host

    def _restore_prompt(self, pending: PendingPrompt) -> None:
        restore_pending_submission(
            self._host.app,
            self._host.state,
            pending.raw_draft,
            prompt=pending.prompt,
            queued=pending.queued,
        )
        self._host.refresh_status()

    def _can_apply_fork(self, expected_thread_id: str) -> bool:
        st = self._host.state
        return (
            st.turn_state.session_id == expected_thread_id
            and not st.turn_state.is_active
            and not self._host.is_submitting()
        )

    async def _apply_fork(
        self,
        expected_thread_id: str,
        checkpoint: CheckpointRef | None,
        *,
        pending: PendingPrompt | None = None,
    ) -> ForkResult | None:
        if not self._can_apply_fork(expected_thread_id):
            if pending is not None:
                self._restore_prompt(pending)
            self._host.append_error("Session changed before fork could be applied.")
            return None
        try:
            result = await fork_busy_checkpoint(
                self._host.get_runtime(), expected_thread_id, checkpoint
            )
        except (LookupError, ConcurrentRunError, RuntimeError, OSError, ValueError) as exc:
            if pending is not None:
                self._restore_prompt(pending)
            self._host.append_error(f"Could not fork checkpoint: {exc}")
            return None
        await self._host.apply_action(
            CommandAction(
                notice=format_fork_notice(result),
                new_thread_id=result.thread_id,
                hydrate_thread=True,
                clear_transcript=True,
            )
        )
        return result

    async def _lookup_checkpoint(
        self, thread_id: str, *, pending: PendingPrompt | None = None
    ) -> tuple[bool, CheckpointRef | None]:
        try:
            has_checkpoint, checkpoint = await resolve_busy_checkpoint(
                self._host.get_runtime(), thread_id
            )
        except (LookupError, ConcurrentRunError, RuntimeError, OSError, ValueError) as exc:
            self._host.append_error(f"Session is busy; could not check checkpoints: {exc}")
            if pending is not None:
                self._restore_prompt(pending)
            return False, None
        if not has_checkpoint:
            self._host.append_error(NO_CHECKPOINT_NOTICE)
            if pending is not None:
                self._restore_prompt(pending)
            return False, None
        return True, checkpoint

    async def handle_busy_prompt(self, pending: PendingPrompt) -> None:
        """Offer an explicit fork when a settled checkpoint exists, else restore the draft."""
        ok, checkpoint = await self._lookup_checkpoint(pending.thread_id, pending=pending)
        if not ok:
            return

        async def _on_decision(decision: BusyDecision | None) -> None:
            if decision != "fork":
                self._restore_prompt(pending)
                self._host.append_notice(STAYED_NOTICE)
                return
            result = await self._apply_fork(pending.thread_id, checkpoint, pending=pending)
            if result is not None:
                self._host.state.queued_prompts.extend(pending.queued)
                await self._host.submit_prepared(
                    pending.prompt, pending.display_text, pending.raw_draft
                )

        self._host.app.push_screen(
            BusySessionModal(action_label="Fork checkpoint and run"), _on_decision
        )

    async def handle_busy_compaction(self, pending: BusyCompaction) -> None:
        """Offer an explicit fork-and-compact when /compact hits another active writer."""
        ok, checkpoint = await self._lookup_checkpoint(pending.thread_id)
        if not ok:
            return

        async def _on_decision(decision: BusyDecision | None) -> None:
            if decision != "fork":
                self._host.app.query_one("#composer", Composer).focus()
                self._host.append_notice(STAYED_NOTICE)
                return
            result = await self._apply_fork(pending.thread_id, checkpoint)
            if result is None:
                return
            notice, is_error = await compact_forked_thread(
                self._host.get_runtime(), result.thread_id, pending
            )
            await self._host.apply_action(CommandAction(notice=notice, is_error=is_error))
            self._host.app.query_one("#composer", Composer).focus()

        self._host.app.push_screen(
            BusySessionModal(action_label="Fork checkpoint and compact"), _on_decision
        )
