"""Textual 8 TUI application consuming Py's AG-UI 1.0 event stream."""

import asyncio
import time
from collections import deque
from typing import ClassVar

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll

from py_agent.config import PySettings
from py_agent.interfaces.tui.commands import (
    CommandAction,
    SlashCommandRouter,
    apply_queue_command,
    build_slash_command_specs,
    collect_status_items,
    resolve_tui_contributions,
)
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.palette import PyCommandProvider
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu
from py_agent.interfaces.tui.stream import TranscriptStreamController
from py_agent.interfaces.tui.tree_modal import SessionTreeModal
from py_agent.interfaces.tui.widgets import (
    StatusBar,
    SystemNoticeCard,
    UserMessageCard,
    WelcomeBanner,
)
from py_agent.plugins import PluginRegistry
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

CTRL_C_EXIT_WINDOW_SECONDS = 1.0


class PyApp(App[None]):
    """Interactive Textual TUI driven strictly by AG-UI 1.0 events."""

    TITLE = "Py"
    CSS_PATH = "styles.tcss"
    COMMANDS = App.COMMANDS | {PyCommandProvider}
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "ctrl_c", "Quit (2x)"),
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
        self.theme = "tokyo-night"
        self._runtime = runtime
        self._settings = settings
        self._model = settings.model
        self._base_model = settings.model
        self._plugin_names: tuple[str, ...] = plugins.names if plugins is not None else ()
        self._reasoning_label = (
            "off" if settings.reasoning_effort is False else str(settings.reasoning_effort)
        )
        self._initial_thread_requested = thread_id is not None and len(thread_id.strip()) > 0
        self._turn_state = TurnState(session_id=thread_id if thread_id is not None else "")
        self._runtime_entered = False
        self._active_task: asyncio.Task[None] | None = None
        self._queued_prompts: deque[tuple[str, str]] = deque()
        self._last_ctrl_c_at: float | None = None
        self._stream = TranscriptStreamController()

        self._contributions = resolve_tui_contributions(plugins, settings)
        self._commands = SlashCommandRouter(self._contributions)
        self._slash_menu = SlashCommandMenu()
        self._slash_menu.set_commands(build_slash_command_specs(self._contributions))
        self._status_bar = StatusBar(collect_status_items(self._contributions))

    @property
    def runtime(self) -> AgentRuntime:
        """Expose the active AG-UI runtime to the Command Palette provider."""
        return self._runtime

    def run_palette_command(self, raw_command: str) -> None:
        """Dispatch a slash command chosen from the Textual Command Palette."""
        self.call_later(self._handle_slash_command, raw_command)

    def compose(self) -> ComposeResult:
        """Build the main Pi-inspired TUI layout."""
        with VerticalScroll(id="transcript"):
            yield WelcomeBanner(str(self._settings.resolved_workspace))
        yield self._slash_menu
        yield Composer(slash_menu=self._slash_menu)
        yield self._status_bar

    async def on_mount(self) -> None:
        """Acquire runtime resources, hydrate resumed threads, and focus the composer."""
        await self._runtime.__aenter__()
        self._runtime_entered = True
        transcript = self.query_one("#transcript", VerticalScroll)
        transcript.can_focus = False
        info = self._runtime.session_info(self._turn_state.session_id)
        if len(info.model) > 0:
            self._model = info.model
            self._base_model = info.model
        skills = await self._runtime.list_skill_summaries()
        self._slash_menu.set_commands(build_slash_command_specs(self._contributions, skills))
        self.query_one("#welcome-banner", WelcomeBanner).refresh_banner(
            workspace=info.workspace,
            skills=self._runtime.list_skills(),
            plugins=self._plugin_names,
        )
        if len(self._turn_state.session_id) == 0:
            self._turn_state = switch_session(self._turn_state, await self._runtime.new_session())
        elif self._initial_thread_requested:
            tid = self._turn_state.session_id
            await self._stream.hydrate_thread(self._runtime, tid, transcript)
        self._refresh_status()
        self.query_one("#composer", Composer).focus()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Keep the composer focused whenever the user clicks inside the terminal window."""
        if (
            len(self.screen_stack) == 1
            and not isinstance(event.widget, Composer)
            and type(event.widget).__name__ != "CollapsibleTitle"
        ):
            self.query_one("#composer", Composer).focus()

    async def on_unmount(self) -> None:
        """Cancel any active turn and cleanly release the runtime."""
        self._queued_prompts.clear()
        if self._active_task is not None and not self._active_task.done():
            self._runtime.cancel(self._turn_state.session_id)
            self._active_task.cancel()
        if self._runtime_entered:
            await self._runtime.__aexit__(None, None, None)
            self._runtime_entered = False

    def action_ctrl_c(self) -> None:
        """Clear the composer on first Ctrl+C; exit on a quick second Ctrl+C."""
        now = time.monotonic()
        if (
            self._last_ctrl_c_at is not None
            and (now - self._last_ctrl_c_at) <= CTRL_C_EXIT_WINDOW_SECONDS
        ):
            self.exit()
            return
        self._last_ctrl_c_at = now
        self.query_one("#composer", Composer).clear_input()
        hint = (
            "Press Ctrl+C again to exit (Esc cancels run)"
            if self._turn_state.is_active
            else "Press Ctrl+C again to exit"
        )
        self.notify(hint, timeout=1.5)

    def action_cancel_run(self) -> None:
        """Cancel the currently running agent turn and clear any queued follow-ups."""
        if self._turn_state.phase != TurnPhase.RUNNING:
            return
        if self._runtime.cancel(self._turn_state.session_id):
            dropped = len(self._queued_prompts)
            self._queued_prompts.clear()
            self._turn_state = request_cancel(self._turn_state)
            suffix = f" (cleared {dropped} queued)" if dropped > 0 else ""
            self._append_notice(f"Cancelling active run…{suffix}")
            self._refresh_status()

    async def action_new_session(self) -> None:
        """Start a fresh conversation thread and reset the transcript."""
        if self._turn_state.is_active:
            self._append_notice("Wait for or cancel the active run first.", is_error=True)
            return
        session_id = await self._runtime.new_session()
        self._turn_state = switch_session(self._turn_state, session_id)
        self._stream.reset_session()
        await self.query_one("#transcript", VerticalScroll).remove_children()
        self._append_notice(f"Started new session: {self._turn_state.session_id}")
        self._refresh_status()

    async def action_clear_transcript(self) -> None:
        """Clear displayed transcript widgets while keeping session history."""
        if self._turn_state.is_active:
            self._append_notice("Wait for or cancel the active run first.", is_error=True)
            return
        await self.query_one("#transcript", VerticalScroll).remove_children()

    async def on_composer_submitted(self, message: Composer.Submitted) -> None:
        """Route submitted input either to slash commands, active turn, or follow-up queue."""
        prompt = message.value
        if prompt.startswith("/"):
            await self._handle_slash_command(prompt)
            return
        await self._start_prompt_turn(prompt, display_text=message.display)

    async def _start_prompt_turn(self, prompt: str, *, display_text: str) -> None:
        if self._turn_state.is_active:
            self._queued_prompts.append((prompt, display_text))
            idx = len(self._queued_prompts)
            self._append_notice(f"Queued follow-up (#{idx}): {display_text}")
            self._refresh_status()
            return
        transcript = self.query_one("#transcript", VerticalScroll)
        await transcript.mount(UserMessageCard(display_text))
        transcript.scroll_end(animate=False)
        self._turn_state = start_turn(self._turn_state)
        self._refresh_status()
        self._active_task = asyncio.create_task(self._execute_turn(prompt))

    async def _handle_slash_command(self, raw_input: str) -> None:
        action = await self._commands.dispatch(
            raw_input,
            runtime=self._runtime,
            current_model=self._model,
            current_thread_id=self._turn_state.session_id,
            is_active=self._turn_state.is_active,
        )
        await self._apply_command_action(action)

    async def _apply_command_action(self, action: CommandAction) -> None:
        if action.should_quit:
            self.exit()
            return
        if action.open_tree:
            await self._open_session_tree()
            return
        if action.show_queue:
            self._append_notice(apply_queue_command(self._queued_prompts, clear=action.clear_queue))
            self._refresh_status()
            return
        if not self._apply_session_and_model_updates(action):
            return
        if action.clear_transcript:
            await self.query_one("#transcript", VerticalScroll).remove_children()
        if action.hydrate_thread:
            await self._stream.hydrate_thread(
                self._runtime,
                self._turn_state.session_id,
                self.query_one("#transcript", VerticalScroll),
            )
        if action.notice is not None:
            self._append_notice(action.notice, is_error=action.is_error)
        self._refresh_status()
        if action.submit_prompt is not None:
            display = action.submit_display or action.submit_prompt
            await self._start_prompt_turn(action.submit_prompt, display_text=display)

    def _apply_session_and_model_updates(self, action: CommandAction) -> bool:
        if action.new_thread_id is not None:
            try:
                self._turn_state = switch_session(self._turn_state, action.new_thread_id)
                self._stream.reset_session()
            except LifecycleError as exc:
                self._append_notice(str(exc), is_error=True)
                return False
        if action.new_model is not None:
            self._model = action.new_model
        return True

    async def _open_session_tree(self) -> None:
        sessions = await self._runtime.list_sessions()
        if len(sessions) == 0:
            self._append_notice("No persisted sessions to display in tree.")
            return
        self.push_screen(
            SessionTreeModal(sessions, self._turn_state.session_id),
            self._on_tree_branch_selected,
        )

    def _on_tree_branch_selected(self, selected_thread: str | None) -> None:
        if selected_thread is not None and selected_thread != self._turn_state.session_id:
            self.call_later(self._handle_slash_command, f"/resume {selected_thread}")

    async def _execute_turn(self, prompt: str) -> None:
        self._stream.reset()
        transcript = self.query_one("#transcript", VerticalScroll)
        request = RunRequest(
            thread_id=self._turn_state.session_id,
            prompt=prompt,
            model_override=self._model if self._model != self._base_model else None,
        )
        was_cancelled = False
        failed = False
        try:
            await self._stream.consume_turn(
                self._runtime,
                request,
                transcript,
                on_context_change=self._refresh_status,
            )
        except asyncio.CancelledError:
            was_cancelled = True
            self._append_notice("Run cancelled.")
        except (RuntimeError, OSError, ValueError, LookupError) as exc:
            failed = True
            self._append_notice(f"Run failed: {exc}", is_error=True)
        finally:
            await self._finalize_turn(was_cancelled=was_cancelled, failed=failed)

    async def _finalize_turn(self, *, was_cancelled: bool, failed: bool) -> None:
        await self._stream.finalize()
        cancelled = was_cancelled or self._turn_state.phase == TurnPhase.CANCELLING
        if self._turn_state.is_active:
            self._turn_state = finish_turn(
                self._turn_state,
                input_delta=self._stream.input_tokens,
                output_delta=self._stream.output_tokens,
            )
        self._refresh_status()
        if not cancelled and not failed and len(self._queued_prompts) > 0:
            self.call_later(self._drain_next_queued_prompt)

    async def _drain_next_queued_prompt(self) -> None:
        if not self._turn_state.is_active and len(self._queued_prompts) > 0:
            next_prompt, next_display = self._queued_prompts.popleft()
            await self._start_prompt_turn(next_prompt, display_text=next_display)

    def _append_notice(self, text: str, *, is_error: bool = False) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        self.call_later(transcript.mount, SystemNoticeCard(text, is_error=is_error))
        self.call_later(transcript.scroll_end, animate=False)

    def _refresh_status(self) -> None:
        info = self._runtime.session_info(self._turn_state.session_id)
        self.query_one("#composer", Composer).set_class(self._turn_state.is_active, "running")
        self._status_bar.refresh_status(
            self._stream.snapshot_status(
                turn_state=self._turn_state,
                info=info,
                model=self._model,
                reasoning=self._reasoning_label,
                queued_count=len(self._queued_prompts),
            )
        )
