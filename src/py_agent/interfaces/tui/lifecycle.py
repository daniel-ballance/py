"""TUI transcript scrolling, turn execution, mount hydration, and mouse-copy lifecycle."""

import asyncio
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from textual.app import App
from textual.containers import VerticalScroll
from textual.geometry import Size
from textual.message import Message
from textual.widget import Widget

from py_agent.config import PySettings, is_ssh_session
from py_agent.interfaces.tui.chrome import reasoning_label_to_level
from py_agent.interfaces.tui.composer import Composer, write_system_clipboard
from py_agent.interfaces.tui.file_index import FilePrompt, TurnPrompt, runtime_paths
from py_agent.interfaces.tui.indicators import PendingQueueStrip, WorkingIndicator
from py_agent.interfaces.tui.panels import DiffNotice
from py_agent.interfaces.tui.session_ops import CompletionCatalog, refresh_slash_completions
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu, build_slash_command_specs
from py_agent.interfaces.tui.sources import SourceList
from py_agent.interfaces.tui.stream import TranscriptStreamController
from py_agent.interfaces.tui.tool_card import ToolCallCard
from py_agent.interfaces.tui.widgets import StatusBar, WelcomeBanner
from py_agent.plugins import PromptHook, TuiExtension
from py_agent.protocol import (
    AgentRuntime,
    ModelCatalogEntry,
    ReloadRequest,
    RunRequest,
    TurnPhase,
    TurnState,
    finish_turn,
    switch_session,
)


class TranscriptScroll(VerticalScroll):
    """Top-aligned transcript container that follows new output only while at the bottom."""

    class FollowChanged(Message):
        """Posted when the Jump-to-latest pill visibility should change."""

        def __init__(self, *, show_jump: bool) -> None:
            super().__init__()
            self.show_jump = show_jump

    def __init__(self, *, widget_id: str = "transcript") -> None:
        super().__init__(id=widget_id)
        self._follow_bottom = True
        self._auto_scrolling = False
        self._jump_visible = False

    def _sync_jump_indicator(self) -> None:
        should_show = self.max_scroll_y > 0 and not self._follow_bottom
        if should_show != self._jump_visible:
            self._jump_visible = should_show
            self.post_message(self.FollowChanged(show_jump=should_show))

    def snap_to_bottom(self) -> None:
        """Re-engage bottom following and jump to the end when scrollable."""
        self._follow_bottom = True
        if self.max_scroll_y > 0:
            self._auto_scrolling = True
            try:
                self.scroll_end(animate=False)
            finally:
                self._auto_scrolling = False
        self._sync_jump_indicator()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Pause following when the user scrolls up; resume once back at the bottom."""
        super().watch_scroll_y(old_value, new_value)
        if self._auto_scrolling:
            return
        if self.max_scroll_y <= 0:
            self._follow_bottom = True
        else:
            self._follow_bottom = new_value >= self.max_scroll_y - 0.5
        self._sync_jump_indicator()

    def watch_virtual_size(self, old_value: Size, new_value: Size) -> None:
        """Keep the viewport pinned to new streamed content only when following the bottom."""
        _ = (old_value, new_value)
        if self._follow_bottom and self.max_scroll_y > 0:
            self._auto_scrolling = True
            try:
                self.scroll_to(y=self.max_scroll_y, animate=False, immediate=True, force=True)
            finally:
                self._auto_scrolling = False
        self._sync_jump_indicator()


@dataclass(slots=True)
class TuiSessionState:
    """Mutable interactive session state shared between PyApp and command actions."""

    turn_state: TurnState
    model: str
    base_model: str
    reasoning_label: str
    base_reasoning_label: str
    reasoning_levels: tuple[str, ...] = ("off", "low", "medium", "high")
    scoped_models: tuple[str, ...] = ()
    tools_expanded: bool = False
    thinking_collapsed: bool = False
    session_label: str | None = None
    models_cache: list[ModelCatalogEntry] = field(default_factory=list)
    workspace_files: list[str] = field(default_factory=list)
    queued_prompts: deque[tuple[TurnPrompt, str]] = field(default_factory=deque)
    prompt_hooks: tuple[PromptHook, ...] = ()


def create_session_state(settings: PySettings, thread_id: str | None) -> TuiSessionState:
    """Initialize interactive TUI session state from settings and an optional thread ID."""
    reasoning = "off" if settings.reasoning_effort is False else str(settings.reasoning_effort)
    return TuiSessionState(
        turn_state=TurnState(session_id=thread_id if thread_id is not None else ""),
        model=settings.model,
        base_model=settings.model,
        reasoning_label=reasoning,
        base_reasoning_label=reasoning,
        scoped_models=tuple(settings.scoped_models),
        thinking_collapsed=settings.hide_thinking,
    )


def build_run_request(state: TuiSessionState, prompt: TurnPrompt) -> RunRequest:
    """Build a RunRequest applying plugin prompt hooks plus model/reasoning overrides."""
    final_prompt = str(prompt)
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
        file_references=prompt.references if isinstance(prompt, FilePrompt) else (),
        model_override=state.model if state.model != state.base_model else None,
        reasoning_effort=reasoning_override,
    )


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


async def execute_turn(runner: TurnRunner, transcript: VerticalScroll, prompt: TurnPrompt) -> None:
    """Execute one streaming turn and finalize TurnState, reload handoff, and queue draining."""
    runner.stream.reset()
    runner.indicator.start("Working")
    request = build_run_request(runner.state, prompt)
    was_cancelled, failed = False, False
    try:
        await runner.stream.consume_turn(
            runner.runtime,
            request,
            transcript,
            on_context_change=runner.refresh_status,
            on_phase_change=runner.indicator.set_phase,
        )
    except asyncio.CancelledError:
        was_cancelled = True
        runner.append_notice("Run cancelled.")
    except (RuntimeError, OSError, ValueError, LookupError) as exc:
        failed = True
        runner.append_error(f"Run failed: {exc}")
    finally:
        runner.indicator.stop()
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
        pending_reload = runner.stream.pending_reload if not cancelled and not failed else None
        if pending_reload is not None:
            runner.handle_reload(pending_reload)
        elif not cancelled and not failed and len(st.queued_prompts) > 0:
            runner.drain_queue()


@dataclass(slots=True)
class MountContext:
    """Host widgets and runtime metadata hydrated when PyApp mounts."""

    runtime: AgentRuntime
    settings: PySettings
    state: TuiSessionState
    stream: TranscriptStreamController
    transcript: VerticalScroll
    banner: WelcomeBanner
    slash_menu: SlashCommandMenu
    available_themes: Sequence[str]
    contributions: Sequence[TuiExtension]
    initial_thread_requested: bool


async def hydrate_mounted_session(ctx: MountContext) -> None:
    """Populate initial session metadata, model catalog, completions, banner, and history."""
    st = ctx.state
    info = ctx.runtime.session_info(st.turn_state.session_id)
    if len(info.model) > 0:
        st.model = st.base_model = info.model
    st.reasoning_levels = tuple(info.reasoning_levels)
    st.reasoning_label = st.base_reasoning_label = info.reasoning_effort
    st.session_label = info.session_label
    st.scoped_models = tuple(ctx.settings.scoped_models)
    st.models_cache = await ctx.runtime.catalog.list_models()
    st.workspace_files = await runtime_paths(ctx.runtime.catalog)
    skills = await ctx.runtime.list_skill_summaries()
    sessions = await ctx.runtime.list_sessions()
    ctx.slash_menu.set_commands(
        build_slash_command_specs(ctx.contributions, skills, skills_enabled=info.skills_enabled)
    )
    refresh_slash_completions(
        ctx.slash_menu,
        CompletionCatalog(
            models=st.models_cache,
            reasoning_levels=st.reasoning_levels,
            available_themes=ctx.available_themes,
            sessions=sessions,
            workspace_files=st.workspace_files,
        ),
    )
    ctx.banner.refresh_banner(
        workspace=info.workspace,
        files=st.workspace_files,
        skills=ctx.runtime.list_skills(),
        plugins=[row.name for row in info.plugin_inventory if row.state == "enabled"],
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


_THINKING_BORDER_CLASSES: tuple[str, ...] = (
    "thinking-off",
    "thinking-minimal",
    "thinking-low",
    "thinking-medium",
    "thinking-high",
    "thinking-xhigh",
    "thinking-max",
)


def scroll_transcript(transcript: TranscriptScroll, direction: str) -> None:
    """Scroll the transcript viewport by page or to its top/bottom bounds."""
    if direction == "page_up":
        transcript.scroll_page_up(animate=False)
    elif direction == "page_down":
        transcript.scroll_page_down(animate=False)
    elif direction == "scroll_home":
        transcript.scroll_home(animate=False)
    elif direction == "scroll_end":
        transcript.snap_to_bottom()


def toggle_all_tools(
    app: App[str | None],
    state: TuiSessionState,
    stream: TranscriptStreamController,
) -> None:
    """Toggle expanded/collapsed state across all mounted and future ToolCallCards."""
    state.tools_expanded = not state.tools_expanded
    stream.default_tools_expanded = state.tools_expanded
    for card in (*app.query(SourceList), *app.query(ToolCallCard), *app.query(DiffNotice)):
        card.set_expanded(expanded=state.tools_expanded)


def restore_queue_to_composer(app: App[str | None], state: TuiSessionState) -> int:
    """Move queued follow-up prompts back into the composer text area."""
    if len(state.queued_prompts) == 0:
        return 0
    items = [display for _prompt, display in state.queued_prompts]
    state.queued_prompts.clear()
    composer = app.query_one("#composer", Composer)
    existing = composer.text.strip()
    composer.load_text("\n\n".join([*items, existing] if len(existing) > 0 else items))
    return len(items)


def refresh_tui_chrome(
    *,
    app: App[str | None],
    runtime: AgentRuntime,
    state: TuiSessionState,
    stream: TranscriptStreamController,
) -> None:
    """Synchronize composer borders, pending queue strip, and footer telemetry."""
    info = runtime.session_info(state.turn_state.session_id)
    if state.session_label is not None and info.session_label != state.session_label:
        info = info.model_copy(update={"session_label": state.session_label})
    composer = app.query_one("#composer", Composer)
    composer.set_class(state.turn_state.is_active, "running")
    active_cls = f"thinking-{state.reasoning_label}"
    for cls in _THINKING_BORDER_CLASSES:
        composer.set_class(cls == active_cls, cls)
    app.query_one("#pending-queue-strip", PendingQueueStrip).update_queue(
        list(state.queued_prompts)
    )
    app.query_one("#status-bar", StatusBar).refresh_status(
        stream.snapshot_status(
            turn_state=state.turn_state,
            info=info,
            model=state.model,
            reasoning=state.reasoning_label,
            queued_count=len(state.queued_prompts),
        )
    )
