"""Admission-first prompt submission guard and turn launch coordination."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import uuid4

from py_agent.interfaces.tui.boot.runtime import DeferredStartup, StartupHost
from py_agent.interfaces.tui.input import steering
from py_agent.interfaces.tui.input.pending import PendingPrompt as QueuedPrompt
from py_agent.interfaces.tui.prompts.questions import interactive_events
from py_agent.interfaces.tui.session.busy import (
    BusyHost,
    BusySessionController,
    PendingPrompt,
    restore_pending_submission,
)
from py_agent.interfaces.tui.session.commands import CommandAction
from py_agent.interfaces.tui.session.selection import (
    TuiSessionState,
    build_run_request,
    session_choice,
    take_choice,
)
from py_agent.interfaces.tui.session.turn_choice import (
    BoundPrompt,
    SubmittedPrompt,
    TurnChoice,
    bind_prompt,
    unwrap_prompt,
)
from py_agent.interfaces.tui.transcript import widgets
from py_agent.interfaces.tui.transcript.lifecycle import TranscriptScroll
from py_agent.interfaces.tui.transcript.turn import (
    STREAM_END,
    AdmittedStream,
    TurnRunner,
    close_event_stream,
    execute_turn,
)
from py_agent.protocol import AgentRuntime, ConcurrentRunError, TurnPhase, start_turn


def _pop_queued_since(
    state: TuiSessionState, prior_ids: frozenset[str]
) -> tuple[QueuedPrompt, ...]:
    kept, added = [], []
    for item in state.queued_prompts:
        (kept if item.id in prior_ids else added).append(item)
    if added:
        state.queued_prompts.clear()
        state.queued_prompts.extend(kept)
    return tuple(added)


@dataclass(slots=True)
class SubmissionHost:
    """Host dependencies required for admission-first prompt submission and busy recovery."""

    startup: StartupHost
    boot: DeferredStartup
    apply_action: Callable[[CommandAction], Awaitable[None]]

    def runtime(self) -> AgentRuntime:
        return self.boot.require(self.startup.runtime)


class PromptSubmissionController:
    """Prefetch AG-UI admission before mutating TurnState or mounting UserMessageCard."""

    def __init__(self, host: SubmissionHost) -> None:
        self._host = host
        self._submitting = False
        self._pending_draft: str | None = None
        self.active_task: asyncio.Task[None] | None = None
        s = host.startup
        self.busy = BusySessionController(
            BusyHost(
                app=s.app,
                get_runtime=host.runtime,
                state=s.state,
                is_submitting=lambda: self._submitting,
                append_notice=s.append_notice,
                append_error=s.append_error,
                refresh_status=s.refresh_status,
                apply_action=host.apply_action,
                submit_prepared=self._submit_prepared,
            )
        )

    async def _submit_prepared(
        self, prompt: SubmittedPrompt, display_text: str, raw_draft: str
    ) -> None:
        await self.start_prompt_turn(prompt, display_text=display_text, raw_draft=raw_draft)

    def remember_draft(self, raw_draft: str) -> None:
        self._pending_draft = raw_draft

    @property
    def is_submitting(self) -> bool:
        return self._submitting

    @property
    def is_busy_locally(self) -> bool:
        return self._host.startup.state.turn_state.is_active or self._submitting

    def _transcript(self) -> TranscriptScroll:
        return self._host.startup.app.query_one("#transcript", TranscriptScroll)

    def _build_runner(self) -> TurnRunner:
        h = self._host
        return h.startup.make_turn_runner(
            drain_queue=lambda: h.startup.app.call_later(self.drain_next_queued),
            handle_reload=h.boot.require(h.boot.modals).schedule_self_reload,
        )

    def _bind(self, prompt: SubmittedPrompt, choice: TurnChoice | None) -> BoundPrompt:
        if isinstance(prompt, BoundPrompt):
            return prompt
        return bind_prompt(prompt, choice or take_choice(self._host.startup.state))

    async def drain_next_queued(self) -> None:
        """Launch the next queued prompt once the session is locally idle."""
        s = self._host.startup
        if not self.is_busy_locally and len(s.state.queued_prompts) > 0:
            next_prompt, next_display = steering.next_prompt(s.state, s.settings)
            choice = None if isinstance(next_prompt, BoundPrompt) else session_choice(s.state)
            await self.start_prompt_turn(next_prompt, display_text=next_display, choice=choice)

    async def start_prompt_turn(
        self,
        prompt: SubmittedPrompt,
        *,
        display_text: str,
        followup: bool = False,
        choice: TurnChoice | None = None,
        raw_draft: str | None = None,
    ) -> None:
        """Queue input if locally busy/submitting, otherwise launch admission-first turn."""
        h, s = self._host, self._host.startup
        pending_draft, self._pending_draft = self._pending_draft, None
        if self.is_busy_locally:
            is_followup = followup or s.state.turn_state.phase != TurnPhase.RUNNING
            payload: SubmittedPrompt = self._bind(prompt, choice) if is_followup else prompt
            await steering.submit_pending(
                h.runtime(), s.state, (payload, display_text), followup=is_followup
            )
            s.refresh_status()
            return
        bound = self._bind(prompt, choice)
        self._submitting = True
        draft = raw_draft or pending_draft or display_text
        self.active_task = asyncio.create_task(
            self._admit_and_execute(bound, display_text=display_text, raw_draft=draft)
        )

    async def execute_direct(self, prompt: SubmittedPrompt) -> None:
        """Run one turn directly without pre-admission (used by unit harnesses)."""
        await execute_turn(self._build_runner(), self._transcript(), prompt)
        if not self._host.boot.unmounting:
            await self._host.startup.extensions.panels.refresh_views("py.workspace")

    def _restore_failed_admission(
        self, prompt: SubmittedPrompt, raw_draft: str, prior_queued: frozenset[str]
    ) -> None:
        h, s = self._host, self._host.startup
        if not h.boot.unmounting:
            queued = _pop_queued_since(s.state, prior_queued)
            restore_pending_submission(
                s.app, s.state, raw_draft, prompt=unwrap_prompt(prompt), queued=queued
            )
            s.refresh_status()

    async def _open_admitted(
        self, prompt: SubmittedPrompt, *, display_text: str, raw_draft: str
    ) -> AdmittedStream | None:
        h, s = self._host, self._host.startup
        prior_queued = frozenset(item.id for item in s.state.queued_prompts)
        request = build_run_request(s.state, prompt)
        request.run_id = uuid4().hex
        stream = interactive_events(h.runtime(), request, self._transcript(), s.indicator.set_phase)
        try:
            first_event = await anext(stream, STREAM_END)
        except ConcurrentRunError:
            self._submitting = False
            await close_event_stream(stream)
            queued = _pop_queued_since(s.state, prior_queued)
            await self.busy.handle_busy_prompt(
                PendingPrompt(
                    thread_id=request.thread_id,
                    prompt=prompt,
                    display_text=display_text,
                    raw_draft=raw_draft,
                    queued=queued,
                )
            )
            return None
        except asyncio.CancelledError:
            self._submitting = False
            await close_event_stream(stream)
            self._restore_failed_admission(prompt, raw_draft, prior_queued)
            raise
        except (RuntimeError, OSError, ValueError, LookupError) as exc:
            self._submitting = False
            await close_event_stream(stream)
            self._restore_failed_admission(prompt, raw_draft, prior_queued)
            s.append_error(f"Run failed: {exc}")
            return None
        return AdmittedStream(request=request, first_event=first_event, stream=stream)

    async def _admit_and_execute(
        self, prompt: SubmittedPrompt, *, display_text: str, raw_draft: str
    ) -> None:
        admitted = await self._open_admitted(prompt, display_text=display_text, raw_draft=raw_draft)
        if admitted is None:
            return
        h, s = self._host, self._host.startup
        transcript = self._transcript()
        if not transcript.is_attached or h.boot.unmounting:
            self._submitting = False
            await close_event_stream(admitted.stream)
            return
        s.state.turn_state = start_turn(s.state.turn_state)
        s.state.active_choice = prompt.choice if isinstance(prompt, BoundPrompt) else None
        self._submitting = False
        await transcript.mount(widgets.UserMessageCard(display_text))
        transcript.snap_to_bottom()
        s.refresh_status()
        await execute_turn(self._build_runner(), transcript, prompt, admitted=admitted)
        if not h.boot.unmounting:
            await s.extensions.panels.refresh_views("py.workspace")
