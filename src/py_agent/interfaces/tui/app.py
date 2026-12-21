"""Textual 8 TUI application consuming Py's AG-UI 1.0 event stream."""

import asyncio
import time
from collections.abc import Iterable
from typing import ClassVar

from textual import events, on
from textual.app import ComposeResult, SystemCommand
from textual.binding import BindingType
from textual.screen import Screen

from py_agent._shims.textual_stream_layout import StreamingApp
from py_agent.config import PySettings
from py_agent.interfaces.tui import steering
from py_agent.interfaces.tui.actions import (
    TranscriptScroll,
    TurnRunner,
    apply_command_action,
    execute_turn,
    handle_mouse_release,
)
from py_agent.interfaces.tui.commands import SlashCommandRouter
from py_agent.interfaces.tui.composer import Composer
from py_agent.interfaces.tui.extensions import TuiExtensions
from py_agent.interfaces.tui.file_index import TurnPrompt, attach_paths
from py_agent.interfaces.tui.hotkeys import shortcut
from py_agent.interfaces.tui.indicators import JumpToEndBar, PendingQueueStrip, WorkingIndicator
from py_agent.interfaces.tui.key_dispatch import KeyRouter
from py_agent.interfaces.tui.lifecycle import (
    create_session_state,
    refresh_tui_chrome,
    scroll_transcript,
)
from py_agent.interfaces.tui.modals_controller import ModalHost, TuiModalController
from py_agent.interfaces.tui.palette import PY_APP_BINDINGS, PyCommandProvider
from py_agent.interfaces.tui.session_ops import edit_text_in_external_editor
from py_agent.interfaces.tui.shell_exec import BangShellBuffer
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu
from py_agent.interfaces.tui.startup import StartupHost, TuiStartupHydrator
from py_agent.interfaces.tui.stream import TranscriptStreamController
from py_agent.interfaces.tui.widgets import SystemNoticeCard, UserMessageCard, WelcomeBanner
from py_agent.plugins import PluginRegistry
from py_agent.protocol import AgentRuntime, TurnPhase, TurnState, request_cancel, start_turn
from py_agent.protocol.runtime import CachedSessionInfo

CTRL_C_EXIT_WINDOW_SECONDS = 1.0


class PyApp(StreamingApp, inherit_bindings=False):
    """Interactive Textual TUI driven strictly by AG-UI 1.0 events."""

    TITLE = "Py"
    CSS_PATH = "styles.tcss"
    COMMAND_PALETTE_BINDING = "f1"
    COMMANDS = StreamingApp.COMMANDS | {PyCommandProvider}
    BINDINGS: ClassVar[list[BindingType]] = PY_APP_BINDINGS

    def __init__(
        self,
        runtime: AgentRuntime,
        settings: PySettings,
        *,
        plugins: PluginRegistry | None = None,
        thread_id: str | None = None,
        open_session_picker: bool = False,
    ) -> None:
        super().__init__(ansi_color=True)
        self.theme = settings.theme if settings.theme in self.available_themes else "tokyo-night"
        self._runtime, self._settings, self._plugins = runtime, settings, plugins
        self._state = create_session_state(settings, thread_id)
        self._queued_prompts = self._state.queued_prompts
        self._bang, self._slash_menu = BangShellBuffer(), SlashCommandMenu()
        self._initial_thread_requested = thread_id is not None and len(thread_id.strip()) > 0
        self._open_session_picker, self._runtime_entered = open_session_picker, False
        self._startup_prompt: str | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._last_ctrl_c_at: float | None = None
        self._stream, self._commands = TranscriptStreamController(), SlashCommandRouter()
        self._key_router = KeyRouter(self, self.action_ctrl_c, self.run_palette_command)
        self._extensions = TuiExtensions(
            runtime, self._state, self._stream, self._commands, self._refresh_status
        )
        self._contributions = self._extensions.contributions
        self._jump_to_end, self._working_indicator = JumpToEndBar(), WorkingIndicator()
        self._pending_queue, self._status_bar = PendingQueueStrip(), self._extensions.status_bar()
        self._startup = TuiStartupHydrator(
            StartupHost(
                self,
                self._runtime,
                self._state,
                self._stream,
                self._slash_menu,
                self._contributions,
                self._refresh_status,
                self._extensions.panels.refresh_views,
            )
        )
        self._modals = self._build_modals()

    def _build_modals(self) -> TuiModalController:
        return TuiModalController(
            ModalHost(
                app=self,
                runtime=self._runtime,
                settings=self._settings,
                state=self._state,
                stream=self._stream,
                slash_menu=self._slash_menu,
                contributions=self._contributions,
                append_notice=self._append_notice,
                append_error=lambda txt: self._append_notice(txt, is_error=True),
                refresh_status=self._refresh_status,
                reset_session=self._reset_session_buffers,
                on_session_selected=self._on_tree_branch_selected,
                start_turn=lambda p, d: self._start_prompt_turn(p, display_text=d),
                reload_extensions=self._reload_tui_extensions,
                client_inventory=lambda: self._commands.client_inventory,
                startup=self._startup,
            )
        )

    def _reload_tui_extensions(self) -> PySettings:
        if self._plugins is not None:
            self._settings = self._plugins.settings or self._settings
        self._extensions.configure(self._plugins, self._settings)
        self.call_later(self._extensions.panels.refresh_views)
        return self._settings

    @property
    def _turn_state(self) -> TurnState:
        return self._state.turn_state

    @property
    def runtime(self) -> AgentRuntime:
        return self._runtime

    def queue_startup_prompt(self, prompt: str) -> None:
        self._startup_prompt = prompt

    def get_system_commands(self, screen: Screen) -> Iterable[SystemCommand]:
        for command in super().get_system_commands(screen):
            yield command._replace(discover=False)

    def run_palette_command(self, raw_command: str) -> None:
        self.call_later(self._handle_slash_command, raw_command)

    def compose(self) -> ComposeResult:
        with TranscriptScroll():
            yield WelcomeBanner("")
        yield from (self._jump_to_end, self._working_indicator, self._pending_queue)
        yield from (self._extensions.panels, self._slash_menu)
        yield Composer(slash_menu=self._slash_menu)
        yield self._status_bar

    async def on_mount(self) -> None:
        await self._runtime.__aenter__()
        self._runtime_entered = True
        self._extensions.configure(self._plugins, self._settings)
        transcript = self.query_one("#transcript", TranscriptScroll)
        transcript.can_focus = False
        composer = self.query_one("#composer", Composer)
        composer.set_workspace(self._settings.resolved_workspace, self._runtime.catalog)
        await self._startup.mount(
            self._settings,
            transcript,
            self.query_one("#welcome-banner", WelcomeBanner),
            initial_thread_requested=self._initial_thread_requested,
        )
        if self._open_session_picker:
            self.call_later(self._modals.open_session_picker)
        elif self._startup_prompt is not None and len(self._startup_prompt.strip()) > 0:
            prompt, self._startup_prompt = self._startup_prompt, None
            self.call_later(self._start_prompt_turn, prompt, display_text=prompt)

    async def on_event(self, event: events.Event) -> None:
        if not self._key_router.route(event, self._settings.keybindings):
            await super().on_event(event)

    def on_mouse_up(self, event: events.MouseUp) -> None:
        handle_mouse_release(self, event.widget)

    async def on_unmount(self) -> None:
        self._bang.clear_context()
        await self._bang.wait_all()
        self._state.queued_prompts.clear()
        self._working_indicator.stop()
        if self._plugins is not None:
            self._plugins.validate_reload = None
        await self._startup.invalidate()
        if self._active_task is not None and not self._active_task.done():
            self._runtime.cancel(self._state.turn_state.session_id)
            self._active_task.cancel()
        if self._runtime_entered:
            await self._runtime.__aexit__(None, None, None)
            self._runtime_entered = False

    def action_ctrl_c(self) -> None:
        now, prev = time.monotonic(), self._last_ctrl_c_at
        if prev is not None and (now - prev) <= CTRL_C_EXIT_WINDOW_SECONDS:
            self.exit(self._state.turn_state.session_id or None)
            return
        self._last_ctrl_c_at = now
        self.query_one("#composer", Composer).clear_input()
        key = shortcut("app.clear")
        self.notify(f"Press {key} again to quit", timeout=CTRL_C_EXIT_WINDOW_SECONDS)

    def action_cancel_run(self) -> None:
        if self._state.turn_state.phase != TurnPhase.RUNNING:
            self._bang.cancel()
            return
        if self._runtime.cancel(self._state.turn_state.session_id):
            steering.handoff_steers(self._state)
            restored = steering.restore_queue_to_composer(self, self._state)
            self._state.turn_state = request_cancel(self._state.turn_state)
            self._working_indicator.set_phase("Cancelling")
            if restored > 0:
                noun = "prompt" if restored == 1 else "prompts"
                self._append_notice(f"Restored {restored} queued {noun} to the editor")
            self._refresh_status()

    async def action_shortcut(self, name: str) -> None:
        await self._modals.dispatch_shortcut(name, on_cancel=self.action_cancel_run)

    def _reset_session_buffers(self) -> None:
        self._bang.clear_context()
        self._queued_prompts.clear()
        self._state.missed_steers = 0
        self._stream.reset_session()
        self._state.select(self._state.model, self._stream)
        self._extensions.panels.reset()
        self.call_later(self._extensions.panels.refresh_views)

    @on(Composer.Submitted)
    async def _on_composer_submitted(self, message: Composer.Submitted) -> None:
        prompt = message.value
        if prompt.startswith("!"):
            panels = self._extensions.panels
            try:
                self._bang.submit(
                    prompt,
                    self._settings.resolved_workspace,
                    self.query_one("#transcript", TranscriptScroll),
                    None
                    if isinstance(self._runtime.catalog, CachedSessionInfo)
                    else lambda: self.call_later(panels.refresh_views, "py.workspace"),
                )
            except ValueError as exc:
                self._append_notice(str(exc), is_error=True)
            return
        if prompt.startswith("/"):
            await self._handle_slash_command(prompt)
            return
        submitted = attach_paths(prompt, self._bang.prepend_to_prompt(prompt))
        display = prompt if self._state.turn_state.is_active else message.display
        await self._start_prompt_turn(submitted, display_text=display, followup=message.followup)

    @on(Composer.ExitRequested)
    def _on_composer_exit(self) -> None:
        self.exit(self._state.turn_state.session_id or None)

    @on(Composer.DequeueRequested)
    async def _on_composer_dequeue(self) -> None:
        items = await steering.withdraw(self._runtime, self._state)
        self._queued_prompts.extendleft(reversed(items))
        if steering.restore_queue_to_composer(self, self._state) > 0:
            self._refresh_status()

    @on(Composer.ExternalEditorRequested)
    async def _on_composer_external_editor(self) -> None:
        composer = self.query_one("#composer", Composer)
        updated = await edit_text_in_external_editor(self, composer.text)
        if updated is not None:
            steering.replace_composer_text(composer, updated.rstrip("\n"))

    @on(Composer.CopyLastRequested)
    def _on_composer_copy_last(self) -> None:
        self._modals.copy_last_response()

    @on(Composer.ScrollRequested)
    def _on_composer_scroll(self, message: Composer.ScrollRequested) -> None:
        scroll_transcript(self.query_one("#transcript", TranscriptScroll), message.direction)

    @on(TranscriptScroll.FollowChanged)
    def _on_transcript_follow(self, message: TranscriptScroll.FollowChanged) -> None:
        self._jump_to_end.display = message.show_jump

    @on(JumpToEndBar.JumpRequested)
    def _on_jump_to_end(self) -> None:
        self.query_one("#transcript", TranscriptScroll).snap_to_bottom()
        self.query_one("#composer", Composer).focus()

    async def _start_prompt_turn(
        self, prompt: TurnPrompt, *, display_text: str, followup: bool = False
    ) -> None:
        if self._state.turn_state.is_active:
            item = (prompt, display_text)
            await steering.submit_pending(self._runtime, self._state, item, followup=followup)
            self._refresh_status()
            return
        transcript = self.query_one("#transcript", TranscriptScroll)
        await transcript.mount(UserMessageCard(display_text))
        transcript.snap_to_bottom()
        self._state.turn_state = start_turn(self._state.turn_state)
        self._refresh_status()
        self._active_task = asyncio.create_task(self._execute_turn(prompt))

    async def _handle_slash_command(self, raw_input: str) -> None:
        action = await self._commands.dispatch(
            raw_input,
            runtime=self._runtime,
            current_model=self._state.choice,
            current_thread_id=self._state.turn_state.session_id,
            is_active=self._state.turn_state.is_active,
        )
        await apply_command_action(self._modals.build_command_callbacks(), action, raw_input)

    def _on_tree_branch_selected(self, selected_thread: str | None) -> None:
        if selected_thread is not None and selected_thread != self._state.turn_state.session_id:
            self.call_later(self._handle_slash_command, f"/resume {selected_thread}")

    async def _execute_turn(self, prompt: TurnPrompt) -> None:
        runner = TurnRunner(
            runtime=self._runtime,
            state=self._state,
            stream=self._stream,
            indicator=self._working_indicator,
            append_notice=self._append_notice,
            append_error=lambda txt: self._append_notice(txt, is_error=True),
            refresh_status=self._refresh_status,
            drain_queue=lambda: self.call_later(self._drain_next_queued_prompt),
            handle_reload=self._modals.schedule_self_reload,
        )
        await execute_turn(runner, self.query_one("#transcript", TranscriptScroll), prompt)
        await self._extensions.panels.refresh_views("py.workspace")

    async def _drain_next_queued_prompt(self) -> None:
        if not self._state.turn_state.is_active and len(self._state.queued_prompts) > 0:
            next_prompt, next_display = steering.next_prompt(self._state, self._settings)
            await self._start_prompt_turn(next_prompt, display_text=next_display)

    def _append_notice(self, text: str, *, is_error: bool = False) -> None:
        transcript = self.query_one("#transcript", TranscriptScroll)
        self.call_later(transcript.mount, SystemNoticeCard(text, is_error=is_error))

    def _refresh_status(self) -> None:
        refresh_tui_chrome(app=self, runtime=self._runtime, state=self._state, stream=self._stream)
