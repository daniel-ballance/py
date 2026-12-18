"""Textual 8 TUI application consuming Py's AG-UI 1.0 event stream."""

import asyncio
from collections.abc import Callable
from typing import ClassVar

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.widgets import Header, Static

from py_agent.config import PySettings
from py_agent.interfaces.tui.commands import SlashCommandRouter
from py_agent.interfaces.tui.stream import TranscriptStreamController
from py_agent.interfaces.tui.widgets import (
    Composer,
    StatusBar,
    StatusSnapshot,
    SystemNoticeCard,
    UserMessageCard,
)
from py_agent.plugins import PluginContext, PluginRegistry, TuiContribution
from py_agent.protocol import (
    AgentRuntime,
    LifecycleError,
    RunRequest,
    TurnPhase,
    TurnState,
    finish_turn,
    request_cancel,
    start_turn,
    switch_session,
)


class PyApp(App[None]):
    """Interactive Textual TUI driven strictly by AG-UI 1.0 events."""

    TITLE = "Py"
    CSS_PATH = "styles.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("escape", "cancel_run", "Cancel"),
        Binding("ctrl+n", "new_session", "New Session"),
        Binding("ctrl+l", "clear_transcript", "Clear"),
    ]

    def __init__(
        self,
        runtime: AgentRuntime,
        settings: PySettings,
        *,
        plugins: PluginRegistry | None = None,
        thread_id: str | None = None,
    ) -> None:
        super().__init__()
        self._runtime = runtime
        self._settings = settings
        self._model = settings.model
        self._turn_state = TurnState(session_id=thread_id if thread_id is not None else "")
        self._runtime_entered = False
        self._active_task: asyncio.Task[None] | None = None
        self._stream = TranscriptStreamController()

        contributions = self._resolve_tui_contributions(plugins)
        self._commands = SlashCommandRouter(contributions)
        status_items: list[Callable[[], str]] = []
        for contrib in contributions:
            status_items.extend(contrib.status_items)
        self._status_bar = StatusBar(tuple(status_items))

    def _resolve_tui_contributions(
        self,
        plugins: PluginRegistry | None,
    ) -> list[TuiContribution]:
        if plugins is None:
            return []
        ctx = PluginContext(settings=self._settings)
        raw = plugins.interface_contributions("tui", ctx)
        return [item for item in raw if isinstance(item, TuiContribution)]

    def compose(self) -> ComposeResult:
        """Build the main TUI layout."""
        yield Header(show_clock=False)
        with VerticalScroll(id="transcript"):
            yield Static(
                f"Py — workspace: {self._settings.resolved_workspace}",
                classes="welcome-banner",
            )
        yield Composer()
        yield self._status_bar

    async def on_mount(self) -> None:
        """Acquire runtime resources and focus the prompt composer."""
        await self._runtime.__aenter__()
        self._runtime_entered = True
        if len(self._turn_state.session_id) == 0:
            session_id = await self._runtime.new_session()
            self._turn_state = switch_session(self._turn_state, session_id)
        self._refresh_status()
        self.query_one("#composer", Composer).focus()

    async def on_unmount(self) -> None:
        """Cancel any active turn and cleanly release the runtime."""
        if self._active_task is not None and not self._active_task.done():
            self._runtime.cancel(self._turn_state.session_id)
            self._active_task.cancel()
        if self._runtime_entered:
            await self._runtime.__aexit__(None, None, None)
            self._runtime_entered = False

    def action_cancel_run(self) -> None:
        """Cancel the currently running agent turn if one is active."""
        if self._turn_state.phase != TurnPhase.RUNNING:
            return
        if self._runtime.cancel(self._turn_state.session_id):
            self._turn_state = request_cancel(self._turn_state)
            self._append_notice("Cancelling active run…")
            self._refresh_status()

    async def action_new_session(self) -> None:
        """Start a fresh conversation thread and reset the transcript."""
        if self._turn_state.is_active:
            self._append_notice("Wait for or cancel the active run first.", is_error=True)
            return
        session_id = await self._runtime.new_session()
        self._turn_state = switch_session(self._turn_state, session_id)
        await self._clear_transcript()
        self._append_notice(f"Started new session: {self._turn_state.session_id}")
        self._refresh_status()

    async def action_clear_transcript(self) -> None:
        """Clear displayed transcript widgets while keeping session history."""
        await self._clear_transcript()

    async def on_composer_submitted(self, message: Composer.Submitted) -> None:
        """Route submitted input either to slash commands or an agent turn."""
        prompt = message.value
        if prompt.startswith("/"):
            await self._handle_slash_command(prompt)
            return
        if self._turn_state.is_active:
            self._append_notice("A run is already in progress. Press Esc to cancel.")
            return
        transcript = self.query_one("#transcript", VerticalScroll)
        await transcript.mount(UserMessageCard(prompt))
        transcript.scroll_end(animate=False)
        self._turn_state = start_turn(self._turn_state)
        self._refresh_status()
        self._active_task = asyncio.create_task(self._execute_turn(prompt))

    async def _handle_slash_command(self, raw_input: str) -> None:
        action = await self._commands.dispatch(
            raw_input,
            runtime=self._runtime,
            current_model=self._model,
        )
        if action.should_quit:
            self.exit()
            return
        if action.new_thread_id is not None:
            try:
                self._turn_state = switch_session(self._turn_state, action.new_thread_id)
            except LifecycleError as exc:
                self._append_notice(str(exc), is_error=True)
                return
        if action.new_model is not None:
            self._model = action.new_model
        if action.clear_transcript:
            await self._clear_transcript()
        if action.notice is not None:
            self._append_notice(action.notice, is_error=action.is_error)
        self._refresh_status()

    async def _execute_turn(self, prompt: str) -> None:
        self._stream.reset()
        transcript = self.query_one("#transcript", VerticalScroll)
        model_override = self._model if self._model != self._settings.model else None
        request = RunRequest(
            thread_id=self._turn_state.session_id,
            prompt=prompt,
            model_override=model_override,
        )
        try:
            async for event in self._runtime.run_stream(request):
                if await self._stream.handle_event(transcript, event):
                    transcript.scroll_end(animate=False)
        except asyncio.CancelledError:
            self._append_notice("Run cancelled.")
        finally:
            await self._stream.finalize()
            if self._turn_state.is_active:
                self._turn_state = finish_turn(
                    self._turn_state,
                    input_delta=self._stream.input_tokens,
                    output_delta=self._stream.output_tokens,
                )
            self._refresh_status()

    async def _clear_transcript(self) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        await transcript.remove_children()

    def _append_notice(self, text: str, *, is_error: bool = False) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        self.call_later(transcript.mount, SystemNoticeCard(text, is_error=is_error))
        self.call_later(transcript.scroll_end, animate=False)

    def _refresh_status(self) -> None:
        info = self._runtime.session_info(self._turn_state.session_id)
        self._status_bar.refresh_status(
            StatusSnapshot(
                model=self._model,
                thread_id=self._turn_state.session_id,
                running=self._turn_state.is_active,
                input_tokens=self._turn_state.tokens.input_tokens,
                output_tokens=self._turn_state.tokens.output_tokens,
                skills_count=info.skills_count,
            )
        )
