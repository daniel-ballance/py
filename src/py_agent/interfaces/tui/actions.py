"""TUI session state and command-action dispatcher keeping PyApp compact."""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from textual.app import App
from textual.containers import VerticalScroll
from textual.geometry import Size
from textual.widget import Widget

from py_agent.config import is_ssh_session
from py_agent.interfaces.tui.chrome import reasoning_label_to_level
from py_agent.interfaces.tui.commands import (
    CommandAction,
    apply_reasoning_command,
    apply_theme_command,
)
from py_agent.interfaces.tui.composer import Composer, write_system_clipboard
from py_agent.interfaces.tui.slash_menu import (
    SlashCommandMenu,
    apply_queue_command,
    build_slash_command_specs,
)
from py_agent.interfaces.tui.stream import TranscriptStreamController
from py_agent.interfaces.tui.tree_modal import SessionTreeModal
from py_agent.interfaces.tui.widgets import WelcomeBanner
from py_agent.plugins import PromptHook, TuiContribution
from py_agent.protocol import (
    AgentRuntime,
    LifecycleError,
    RunRequest,
    TurnPhase,
    TurnState,
    finish_turn,
    switch_session,
)


class TranscriptScroll(VerticalScroll):
    """Top-aligned transcript container that follows new output only while at the bottom."""

    def __init__(self, *, widget_id: str = "transcript") -> None:
        super().__init__(id=widget_id)
        self._follow_bottom = True
        self._auto_scrolling = False

    def snap_to_bottom(self) -> None:
        """Re-engage bottom following and jump to the end when scrollable."""
        self._follow_bottom = True
        if self.max_scroll_y > 0:
            self._auto_scrolling = True
            try:
                self.scroll_end(animate=False)
            finally:
                self._auto_scrolling = False

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Pause following when the user scrolls up; resume once back at the bottom."""
        super().watch_scroll_y(old_value, new_value)
        if self._auto_scrolling:
            return
        if self.max_scroll_y <= 0:
            self._follow_bottom = True
        else:
            self._follow_bottom = new_value >= self.max_scroll_y - 0.5

    def watch_virtual_size(self, old_value: Size, new_value: Size) -> None:
        """Keep the viewport pinned to new streamed content only when following the bottom."""
        _ = (old_value, new_value)
        if self._follow_bottom and self.max_scroll_y > 0:
            self._auto_scrolling = True
            try:
                self.scroll_to(y=self.max_scroll_y, animate=False, immediate=True)
            finally:
                self._auto_scrolling = False


@dataclass(slots=True)
class TuiSessionState:
    """Mutable interactive session state shared between PyApp and command actions."""

    turn_state: TurnState
    model: str
    base_model: str
    reasoning_label: str
    base_reasoning_label: str
    reasoning_levels: tuple[str, ...] = ("off", "low", "medium", "high")
    queued_prompts: deque[tuple[str, str]] = field(default_factory=deque)
    prompt_hooks: tuple[PromptHook, ...] = ()


@dataclass(slots=True)
class CommandCallbacks:
    """Host callbacks invoked while applying a CommandAction."""

    runtime: AgentRuntime
    state: TuiSessionState
    get_theme: Callable[[], tuple[str, Sequence[str]]]
    set_theme: Callable[[str], None]
    exit_app: Callable[[], None]
    append_notice: Callable[[str], None]
    append_error: Callable[[str], None]
    refresh_status: Callable[[], None]
    reset_session: Callable[[], None]
    open_tree: Callable[[SessionTreeModal], None]
    clear_transcript: Callable[[], Awaitable[None]]
    hydrate_thread: Callable[[], Awaitable[None]]
    start_turn: Callable[[str, str], Awaitable[None]]


def _emit(cb: CommandCallbacks, text: str, *, is_error: bool) -> None:
    if is_error:
        cb.append_error(text)
    else:
        cb.append_notice(text)


async def _apply_immediate(cb: CommandCallbacks, action: CommandAction) -> bool:
    st = cb.state
    if action.should_quit:
        cb.exit_app()
        return True
    if action.open_tree:
        sessions = await cb.runtime.list_sessions()
        if len(sessions) == 0:
            cb.append_notice("No persisted sessions to display in tree.")
        else:
            cb.open_tree(SessionTreeModal(sessions, st.turn_state.session_id))
        return True
    if action.show_queue:
        cb.append_notice(apply_queue_command(st.queued_prompts, clear=action.clear_queue))
        cb.refresh_status()
        return True
    if action.new_reasoning is not None:
        lvl, note, is_err = apply_reasoning_command(
            action.new_reasoning,
            current=st.reasoning_label,
            allowed=st.reasoning_levels,
            model=st.model,
        )
        if lvl is not None:
            st.reasoning_label = lvl
        _emit(cb, note, is_error=is_err)
        cb.refresh_status()
        return True
    if action.new_theme is not None:
        theme, available_themes = cb.get_theme()
        chosen, note, is_err = apply_theme_command(
            action.new_theme,
            current=theme,
            available=available_themes,
        )
        if chosen is not None:
            cb.set_theme(chosen)
        _emit(cb, note, is_error=is_err)
        return True
    return False


async def apply_command_action(cb: CommandCallbacks, action: CommandAction) -> None:
    """Apply a CommandAction cleanly against the provided host callbacks."""
    if await _apply_immediate(cb, action):
        return
    st = cb.state
    if action.new_thread_id is not None:
        try:
            st.turn_state = switch_session(st.turn_state, action.new_thread_id)
            cb.reset_session()
        except LifecycleError as exc:
            cb.append_error(str(exc))
            return
    if action.new_model is not None:
        st.model = action.new_model
    if action.clear_transcript:
        await cb.clear_transcript()
    if action.hydrate_thread:
        await cb.hydrate_thread()
    if action.notice is not None:
        _emit(cb, action.notice, is_error=action.is_error)
    cb.refresh_status()
    if action.submit_prompt is not None:
        display = action.submit_display or action.submit_prompt
        await cb.start_turn(action.submit_prompt, display)


def build_run_request(state: TuiSessionState, prompt: str) -> RunRequest:
    """Build a RunRequest applying plugin prompt hooks plus model/reasoning overrides."""
    final_prompt = prompt
    for hook in state.prompt_hooks:
        final_prompt = hook(final_prompt)
    reasoning_override = (
        reasoning_label_to_level(state.reasoning_label)
        if state.reasoning_label != state.base_reasoning_label
        else None
    )
    return RunRequest(
        thread_id=state.turn_state.session_id,
        prompt=final_prompt,
        model_override=state.model if state.model != state.base_model else None,
        reasoning_effort=reasoning_override,
    )


@dataclass(slots=True)
class TurnRunner:
    """Host dependencies required to execute one streaming AG-UI turn."""

    runtime: AgentRuntime
    state: TuiSessionState
    stream: TranscriptStreamController
    append_notice: Callable[[str], None]
    append_error: Callable[[str], None]
    refresh_status: Callable[[], None]
    drain_queue: Callable[[], None]


async def execute_turn(runner: TurnRunner, transcript: VerticalScroll, prompt: str) -> None:
    """Execute one streaming turn and finalize TurnState + queued prompt draining."""
    runner.stream.reset()
    request = build_run_request(runner.state, prompt)
    was_cancelled, failed = False, False
    try:
        await runner.stream.consume_turn(
            runner.runtime, request, transcript, on_context_change=runner.refresh_status
        )
    except asyncio.CancelledError:
        was_cancelled = True
        runner.append_notice("Run cancelled.")
    except (RuntimeError, OSError, ValueError, LookupError) as exc:
        failed = True
        runner.append_error(f"Run failed: {exc}")
    finally:
        await runner.stream.finalize()
        st = runner.state
        cancelled = was_cancelled or st.turn_state.phase == TurnPhase.CANCELLING
        if st.turn_state.is_active:
            st.turn_state = finish_turn(
                st.turn_state,
                input_delta=runner.stream.input_tokens,
                output_delta=runner.stream.output_tokens,
            )
        runner.refresh_status()
        if not cancelled and not failed and len(st.queued_prompts) > 0:
            runner.drain_queue()


@dataclass(slots=True)
class MountContext:
    """Host widgets and runtime metadata hydrated when PyApp mounts."""

    runtime: AgentRuntime
    state: TuiSessionState
    stream: TranscriptStreamController
    transcript: VerticalScroll
    banner: WelcomeBanner
    slash_menu: SlashCommandMenu
    contributions: Sequence[TuiContribution]
    plugin_names: tuple[str, ...]
    initial_thread_requested: bool


async def hydrate_mounted_session(ctx: MountContext) -> None:
    """Populate initial session metadata, welcome banner, slash commands, and history."""
    st = ctx.state
    info = ctx.runtime.session_info(st.turn_state.session_id)
    if len(info.model) > 0:
        st.model = info.model
        st.base_model = info.model
    st.reasoning_levels = tuple(info.reasoning_levels)
    st.reasoning_label = info.reasoning_effort
    st.base_reasoning_label = info.reasoning_effort
    skills = await ctx.runtime.list_skill_summaries()
    ctx.slash_menu.set_commands(build_slash_command_specs(ctx.contributions, skills))
    ctx.banner.refresh_banner(
        workspace=info.workspace,
        skills=ctx.runtime.list_skills(),
        plugins=ctx.plugin_names,
    )
    if len(st.turn_state.session_id) == 0:
        st.turn_state = switch_session(st.turn_state, await ctx.runtime.new_session())
    elif ctx.initial_thread_requested:
        await ctx.stream.hydrate_thread(ctx.runtime, st.turn_state.session_id, ctx.transcript)


def handle_mouse_release(app: App[str | None], widget: Widget | None) -> str | None:
    """Auto-copy highlighted text and return focus to the composer after terminal clicks."""
    selected = app.screen.get_selected_text()
    if (selected is None or len(selected) == 0) and isinstance(widget, Composer):
        selected = widget.selected_text
    if selected is not None and len(selected) > 0:
        app.copy_to_clipboard(selected)
        if not app.is_headless and not is_ssh_session():
            app.call_later(write_system_clipboard, selected)
    if (
        len(app.screen_stack) == 1
        and not isinstance(widget, Composer)
        and type(widget).__name__ != "CollapsibleTitle"
    ):
        app.query_one("#composer", Composer).focus()
    return selected if selected is not None and len(selected) > 0 else None
