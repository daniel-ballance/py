"""Textual 8 TUI application consuming Py's AG-UI 1.0 event stream."""

import asyncio
import time
from typing import ClassVar

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll

from py_agent.config import PySettings
from py_agent.interfaces.tui.actions import (
    CommandCallbacks,
    MountContext,
    TuiSessionState,
    TurnRunner,
    apply_command_action,
    execute_turn,
    handle_mouse_release,
    hydrate_mounted_session,
)
from py_agent.interfaces.tui.chrome import cycle_reasoning_label
from py_agent.interfaces.tui.commands import SlashCommandRouter
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.palette import PyCommandProvider
from py_agent.interfaces.tui.shell_exec import BangShellBuffer, parse_bang_input
from py_agent.interfaces.tui.slash_menu import (
    SlashCommandMenu,
    build_slash_command_specs,
    collect_prompt_hooks,
    collect_status_items,
    collect_tool_renderers,
    resolve_tui_contributions,
)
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
    TurnPhase,
    TurnState,
    request_cancel,
    start_turn,
    switch_session,
)

CTRL_C_EXIT_WINDOW_SECONDS = 1.0


class PyApp(App[str | None]):
    """Interactive Textual TUI driven strictly by AG-UI 1.0 events."""

    TITLE = "Py"
    CSS_PATH = "styles.tcss"
    COMMANDS = App.COMMANDS | {PyCommandProvider}
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "ctrl_c", "Quit (2x)"),
        Binding("escape", "cancel_run", "Cancel"),
        Binding("shift+tab", "cycle_reasoning", "Cycle Reasoning", priority=True),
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
        open_session_picker: bool = False,
    ) -> None:
        super().__init__()
        self.theme = "tokyo-night"
        self._runtime = runtime
        self._settings = settings
        self._plugin_names: tuple[str, ...] = plugins.names if plugins is not None else ()
        reasoning = "off" if settings.reasoning_effort is False else str(settings.reasoning_effort)
        self._state = TuiSessionState(
            turn_state=TurnState(session_id=thread_id if thread_id is not None else ""),
            model=settings.model,
            base_model=settings.model,
            reasoning_label=reasoning,
            base_reasoning_label=reasoning,
        )
        self._queued_prompts = self._state.queued_prompts
        self._bang = BangShellBuffer()
        self._initial_thread_requested = thread_id is not None and len(thread_id.strip()) > 0
        self._open_session_picker = open_session_picker
        self._runtime_entered = False
        self._active_task: asyncio.Task[None] | None = None
        self._last_ctrl_c_at: float | None = None
        self._contributions = resolve_tui_contributions(plugins, settings)
        self._state.prompt_hooks = collect_prompt_hooks(self._contributions)
        renderers = collect_tool_renderers(self._contributions)
        self._stream = TranscriptStreamController(tool_renderers=renderers)
        self._commands = SlashCommandRouter(self._contributions)
        self._slash_menu = SlashCommandMenu()
        self._slash_menu.set_commands(build_slash_command_specs(self._contributions))
        self._status_bar = StatusBar(collect_status_items(self._contributions))

    @property
    def _turn_state(self) -> TurnState:
        return self._state.turn_state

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
        transcript.anchor()
        banner = self.query_one("#welcome-banner", WelcomeBanner)
        ctx = MountContext(
            runtime=self._runtime,
            state=self._state,
            stream=self._stream,
            transcript=transcript,
            banner=banner,
            slash_menu=self._slash_menu,
            contributions=self._contributions,
            plugin_names=self._plugin_names,
            initial_thread_requested=self._initial_thread_requested,
        )
        await hydrate_mounted_session(ctx)
        self._refresh_status()
        self.query_one("#composer", Composer).focus()
        if self._open_session_picker:
            self.call_later(self._handle_slash_command, "/tree")

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Auto-copy highlighted text and keep the composer focused on terminal clicks."""
        handle_mouse_release(self, event.widget)

    async def on_unmount(self) -> None:
        """Cancel any active turn and cleanly release the runtime."""
        self._state.queued_prompts.clear()
        if self._active_task is not None and not self._active_task.done():
            self._runtime.cancel(self._state.turn_state.session_id)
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
            self.exit(self._state.turn_state.session_id or None)
            return
        self._last_ctrl_c_at = now
        self.query_one("#composer", Composer).clear_input()

    def action_cycle_reasoning(self) -> None:
        """Cycle reasoning effort strictly across the active model's supported levels."""
        if len(self._state.reasoning_levels) == 0:
            self._append_notice(
                f"Model '{self._state.model}' does not support reasoning effort.",
                is_error=True,
            )
            return
        self._state.reasoning_label = cycle_reasoning_label(
            self._state.reasoning_label, self._state.reasoning_levels
        )
        self._refresh_status()

    def action_cancel_run(self) -> None:
        """Cancel the currently running agent turn and clear any queued follow-ups."""
        if self._state.turn_state.phase != TurnPhase.RUNNING:
            return
        if self._runtime.cancel(self._state.turn_state.session_id):
            dropped = len(self._state.queued_prompts)
            self._state.queued_prompts.clear()
            self._state.turn_state = request_cancel(self._state.turn_state)
            suffix = f" (cleared {dropped} queued)" if dropped > 0 else ""
            self._append_notice(f"Cancelling active run…{suffix}")
            self._refresh_status()

    async def action_new_session(self) -> None:
        """Start a fresh conversation thread and reset the transcript."""
        if self._state.turn_state.is_active:
            self._append_notice("Wait for or cancel the active run first.", is_error=True)
            return
        session_id = await self._runtime.new_session()
        self._state.turn_state = switch_session(self._state.turn_state, session_id)
        self._bang.clear_context()
        self._stream.reset_session()
        await self.query_one("#transcript", VerticalScroll).remove_children()
        self._append_notice(f"Started new session: {self._state.turn_state.session_id}")
        self._refresh_status()

    async def action_clear_transcript(self) -> None:
        """Clear displayed transcript widgets while keeping session history."""
        if self._state.turn_state.is_active:
            self._append_notice("Wait for or cancel the active run first.", is_error=True)
            return
        await self.query_one("#transcript", VerticalScroll).remove_children()

    async def on_composer_submitted(self, message: Composer.Submitted) -> None:
        """Route submitted input to `!`/`!!` shell, slash commands, active turn, or queue."""
        prompt = message.value
        if prompt.startswith("!"):
            cmd, include = parse_bang_input(prompt)
            if len(cmd) == 0:
                self._append_notice(
                    "Usage: !<cmd> (in context) or !!<cmd> (no context)", is_error=True
                )
                return
            transcript = self.query_one("#transcript", VerticalScroll)
            self._bang.launch(
                cmd, self._settings.resolved_workspace, transcript, include_in_context=include
            )
            return
        if prompt.startswith("/"):
            await self._handle_slash_command(prompt)
            return
        enriched = self._bang.prepend_to_prompt(prompt)
        await self._start_prompt_turn(enriched, display_text=message.display)

    async def _start_prompt_turn(self, prompt: str, *, display_text: str) -> None:
        if self._state.turn_state.is_active:
            self._state.queued_prompts.append((prompt, display_text))
            idx = len(self._state.queued_prompts)
            self._append_notice(f"Queued follow-up (#{idx}): {display_text}")
            self._refresh_status()
            return
        transcript = self.query_one("#transcript", VerticalScroll)
        await transcript.mount(UserMessageCard(display_text))
        transcript.scroll_end(animate=False)
        self._state.turn_state = start_turn(self._state.turn_state)
        self._refresh_status()
        self._active_task = asyncio.create_task(self._execute_turn(prompt))

    async def _handle_slash_command(self, raw_input: str) -> None:
        action = await self._commands.dispatch(
            raw_input,
            runtime=self._runtime,
            current_model=self._state.model,
            current_thread_id=self._state.turn_state.session_id,
            is_active=self._state.turn_state.is_active,
        )
        await apply_command_action(self._build_command_callbacks(), action)

    def _build_command_callbacks(self) -> CommandCallbacks:
        async def _clear() -> None:
            await self.query_one("#transcript", VerticalScroll).remove_children()

        async def _hydrate() -> None:
            transcript = self.query_one("#transcript", VerticalScroll)
            await self._stream.hydrate_thread(
                self._runtime, self._state.turn_state.session_id, transcript
            )

        async def _start(prompt: str, display: str) -> None:
            await self._start_prompt_turn(prompt, display_text=display)

        def _reset_session() -> None:
            self._bang.clear_context()
            self._stream.reset_session()

        def _set_theme(name: str) -> None:
            self.theme = name

        def _open_tree(modal: SessionTreeModal) -> None:
            self.push_screen(modal, self._on_tree_branch_selected)

        return CommandCallbacks(
            runtime=self._runtime,
            state=self._state,
            get_theme=lambda: (self.theme, list(self.available_themes)),
            set_theme=_set_theme,
            exit_app=lambda: self.exit(self._state.turn_state.session_id or None),
            append_notice=self._append_notice,
            append_error=lambda txt: self._append_notice(txt, is_error=True),
            refresh_status=self._refresh_status,
            reset_session=_reset_session,
            open_tree=_open_tree,
            clear_transcript=_clear,
            hydrate_thread=_hydrate,
            start_turn=_start,
        )

    def _on_tree_branch_selected(self, selected_thread: str | None) -> None:
        if selected_thread is not None and selected_thread != self._state.turn_state.session_id:
            self.call_later(self._handle_slash_command, f"/resume {selected_thread}")

    async def _execute_turn(self, prompt: str) -> None:
        def _drain() -> None:
            self.call_later(self._drain_next_queued_prompt)

        runner = TurnRunner(
            runtime=self._runtime,
            state=self._state,
            stream=self._stream,
            append_notice=self._append_notice,
            append_error=lambda txt: self._append_notice(txt, is_error=True),
            refresh_status=self._refresh_status,
            drain_queue=_drain,
        )
        await execute_turn(runner, self.query_one("#transcript", VerticalScroll), prompt)

    async def _drain_next_queued_prompt(self) -> None:
        if not self._state.turn_state.is_active and len(self._state.queued_prompts) > 0:
            next_prompt, next_display = self._state.queued_prompts.popleft()
            await self._start_prompt_turn(next_prompt, display_text=next_display)

    def _append_notice(self, text: str, *, is_error: bool = False) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        self.call_later(transcript.mount, SystemNoticeCard(text, is_error=is_error))

    def _refresh_status(self) -> None:
        st = self._state
        info = self._runtime.session_info(st.turn_state.session_id)
        self.query_one("#composer", Composer).set_class(st.turn_state.is_active, "running")
        self._status_bar.refresh_status(
            self._stream.snapshot_status(
                turn_state=st.turn_state,
                info=info,
                model=st.model,
                reasoning=st.reasoning_label,
                queued_count=len(st.queued_prompts),
            )
        )
