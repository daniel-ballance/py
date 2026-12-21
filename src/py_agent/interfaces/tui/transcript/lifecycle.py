"""TUI transcript scrolling, turn execution, mount hydration, and mouse-copy lifecycle."""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from uuid import uuid4

from textual.app import App
from textual.containers import VerticalScroll
from textual.geometry import Size
from textual.message import Message
from textual.widget import Widget

from py_agent.config import PySettings, is_ssh_session
from py_agent.config.keybindings import DEQUEUE, INTERRUPT
from py_agent.interfaces.tui.chrome.indicators import PendingQueueStrip, WorkingIndicator
from py_agent.interfaces.tui.chrome.panels import DiffNotice
from py_agent.interfaces.tui.input.composer import Composer, write_system_clipboard
from py_agent.interfaces.tui.input.file_index import TurnPrompt
from py_agent.interfaces.tui.input.slash_menu import SlashCommandMenu, build_slash_command_specs
from py_agent.interfaces.tui.input.steering import (
    display_steer,
    handoff_steers,
    replace_composer_text,
)
from py_agent.interfaces.tui.keys.hotkeys import composer_hint, label
from py_agent.interfaces.tui.prompts.questions import interactive_events
from py_agent.interfaces.tui.session.ops import (
    REASONING_ORDER,
    CompletionCatalog,
    refresh_effort_completions,
    refresh_slash_completions,
)
from py_agent.interfaces.tui.session.selection import (
    TuiSessionState,
    build_run_request,
    create_session_state,
)
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.transcript.sources import SourceList
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.interfaces.tui.transcript.widgets import StatusBar, WelcomeBanner
from py_agent.plugins import TuiExtension
from py_agent.protocol import (
    AgentRuntime,
    CachedModels,
    ReloadRequest,
    SessionInfo,
    TurnPhase,
    finish_turn,
    switch_session,
)

__all__ = ["TuiSessionState", "build_run_request", "create_session_state", "replace_composer_text"]

INTERRUPTED_NOTICE = "Interrupted"


class TranscriptScroll(VerticalScroll, can_focus=False):
    """Top-aligned transcript container that follows new output only while at the bottom."""

    class FollowChanged(Message):
        """Posted when the Jump-to-latest pill visibility should change."""

        def __init__(self, *, show_jump: bool) -> None:
            super().__init__()
            self.show_jump = show_jump

    def __init__(self, *, widget_id: str = "transcript") -> None:
        super().__init__(id=widget_id)
        self._follow_bottom, self._auto_scrolling = True, False
        self._jump_visible = self._bottom_anchored = False

    def _set_bottom_anchor(self, *, anchored: bool, force: bool = False) -> None:
        if not force and anchored == self._bottom_anchored == self.is_anchored:
            return
        self._bottom_anchored, self._auto_scrolling = anchored, True
        try:
            self.anchor(anchored)
        finally:
            self._auto_scrolling = False
        if anchored and self.max_scroll_y > 0 and self.scroll_y < self.max_scroll_y - 0.5:
            self._scroll_immediate(self.max_scroll_y, force=True)

    def _sync_jump_indicator(self) -> None:
        should_show = self.max_scroll_y > 0 and not self._follow_bottom
        if should_show != self._jump_visible:
            self._jump_visible = should_show
            self.post_message(self.FollowChanged(show_jump=should_show))

    def snap_to_bottom(self) -> None:
        """Re-engage bottom following and jump to the end when scrollable."""
        self._follow_bottom = True
        self._set_bottom_anchor(anchored=self.max_scroll_y > 0, force=self.max_scroll_y > 0)
        self._sync_jump_indicator()

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Pause following on scroll-up; only scrolling down to the bottom resumes it."""
        super().watch_scroll_y(old_value, new_value)
        if self._auto_scrolling:
            return
        down = new_value > old_value
        reach = 2.5 if self._jump_visible and down else 0.5
        at_bottom = new_value >= self.max_scroll_y - reach and (down or self._follow_bottom)
        self._follow_bottom = self.max_scroll_y <= 0 or at_bottom
        self._set_bottom_anchor(anchored=self.max_scroll_y > 0 and self._follow_bottom)
        self._sync_jump_indicator()

    def on_resize(self) -> None:
        """Keep the latest output in view across resizes unless the reader has scrolled away."""
        self.call_after_refresh(self._after_resize)

    def _after_resize(self) -> None:
        if self._follow_bottom:
            self.snap_to_bottom()
        self._sync_jump_indicator()

    def _scroll_immediate(self, y: float, *, force: bool = False) -> None:
        self._auto_scrolling = True
        try:
            self.scroll_to(y=y, animate=False, immediate=True, force=force, release_anchor=False)
        finally:
            self._auto_scrolling = False

    def watch_virtual_size(self, old_value: Size, new_value: Size) -> None:
        """Keep the viewport pinned to new streamed content only when following the bottom."""
        _ = (old_value, new_value)
        max_y = self.max_scroll_y
        if max_y <= 0:
            self._set_bottom_anchor(anchored=False)
            if self.scroll_y != 0:
                self._scroll_immediate(0)
        elif self._follow_bottom and (not self._bottom_anchored or self.scroll_y < max_y - 0.5):
            self._set_bottom_anchor(anchored=True, force=True)
        self._sync_jump_indicator()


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
    request.run_id = runner.state.active_run_id = uuid4().hex
    submitted = runner.state.model

    def refresh_usage() -> None:
        state, stream = runner.state, runner.stream
        if state.model != submitted:
            stream.context_percent = stream.context_fraction = None
            selected = state.selected
            stream.context_window_tokens = selected.context_window if selected else None
        runner.refresh_status()

    was_cancelled, failed = False, False
    try:
        await runner.stream.consume_turn(
            interactive_events(runner.runtime, request, transcript, runner.indicator.set_phase),
            transcript,
            on_context_change=refresh_usage,
            on_steer=lambda receipt: display_steer(
                runner.state, transcript, receipt, runner.refresh_status
            ),
            on_phase_change=runner.indicator.set_phase,
        )
    except asyncio.CancelledError:
        was_cancelled = True
    except (RuntimeError, OSError, ValueError, LookupError) as exc:
        failed = True
        runner.append_error(f"Run failed: {exc}")
    finally:
        runner.indicator.stop()
        if transcript.is_attached:
            await runner.stream.finalize()
            settle_unfinished_tool_cards(transcript)
            st = runner.state
            cancelled = was_cancelled or st.turn_state.phase == TurnPhase.CANCELLING
            if cancelled:
                runner.append_notice(INTERRUPTED_NOTICE)
            handoff_steers(st)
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


async def hydrate_mounted_session(ctx: MountContext) -> SessionInfo:
    """Seed immediate session state, cached models, baseline UI, and history at mount."""
    st = ctx.state
    info = ctx.runtime.session_info(st.turn_state.session_id)
    if len(info.model) > 0:
        st.model = st.base_model = info.model
    st.reasoning_levels = tuple(info.reasoning_levels)
    st.reasoning_label = st.base_reasoning_label = info.reasoning_effort
    st.session_label = info.session_label
    st.scoped_models = tuple(ctx.settings.scoped_models)
    catalog = ctx.runtime.catalog
    cached = catalog.cached_models() if isinstance(catalog, CachedModels) else None
    if cached is not None:
        st.models_cache = cached
    st.on_levels_changed = partial(refresh_effort_completions, ctx.slash_menu)
    st.select(st.model, ctx.stream)
    ctx.slash_menu.set_commands(
        build_slash_command_specs(ctx.contributions, (), skills_enabled=info.skills_enabled)
    )
    refresh_slash_completions(
        ctx.slash_menu,
        CompletionCatalog(
            models=st.models_cache,
            available_themes=ctx.available_themes,
            sessions=(),
            workspace_files=(),
        ),
    )
    ctx.banner.refresh_banner(
        workspace=info.workspace,
        files=(),
        skills=ctx.runtime.list_skills(),
        plugins=[row.name for row in info.plugin_inventory if row.state == "enabled"],
    )
    if len(st.turn_state.session_id) == 0:
        st.turn_state = switch_session(st.turn_state, await ctx.runtime.new_session())
    elif ctx.initial_thread_requested:
        await ctx.stream.hydrate_thread(ctx.runtime, st.turn_state.session_id, ctx.transcript)
    return info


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


def settle_unfinished_tool_cards(transcript: Widget) -> None:
    """Stop the clock on calls a cancelled or failed turn never got a result for."""
    for card in transcript.query(ToolCallCard):
        settled = not card.classes.isdisjoint({"tool-done", "tool-error", "tool-neutral"})
        if not settled and not card.tool_call_id.startswith("bang-"):
            card.set_result("", outcome="interrupted")


def refresh_tui_chrome(
    *,
    app: App[str | None],
    info: SessionInfo,
    pending_count: int,
    state: TuiSessionState,
    stream: TranscriptStreamController,
) -> None:
    """Synchronize composer borders, pending queue strip, and footer telemetry."""
    if state.session_label is not None and info.session_label != state.session_label:
        info = info.model_copy(update={"session_label": state.session_label})
    composer = app.query_one("#composer", Composer)
    composer.set_class(state.turn_state.is_active, "running")
    bindings = composer.keybindings
    app.query_one(WorkingIndicator).interrupt_key = label(bindings, INTERRUPT, first=True).lower()
    composer.placeholder = composer_hint(
        bindings, composer.content_size.width or app.size.width, running=state.turn_state.is_active
    )
    for level in REASONING_ORDER:
        composer.set_class(level == state.reasoning_label, f"thinking-{level}")
    app.query_one("#pending-queue-strip", PendingQueueStrip).update_queue(
        [i.pair for i in state.queued_prompts],
        [i.pair for i in state.steering.values()],
        edit_key=label(bindings, DEQUEUE, first=True).lower() if bindings[DEQUEUE] else "",
    )
    app.query_one("#status-bar", StatusBar).refresh_status(
        stream.snapshot_status(
            turn_state=state.turn_state,
            info=info,
            model=state.model,
            reasoning=state.reasoning_label + (" · Fast*" if state.fast_requested else ""),
            queued_count=len(state.queued_prompts) + pending_count,
        )
    )
