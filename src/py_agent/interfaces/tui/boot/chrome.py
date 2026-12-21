"""Pre-boot chrome rendering, shortcut handling, and cancellation helpers for PyApp."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from textual.app import App

from py_agent.config import PySettings
from py_agent.interfaces.tui.chrome.indicators import WorkingIndicator
from py_agent.interfaces.tui.chrome.panels import PluginPanels
from py_agent.interfaces.tui.input import steering
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.keys.hotkeys import shortcut
from py_agent.interfaces.tui.session.selection import TuiSessionState, clear_once
from py_agent.interfaces.tui.tools.shell_exec import BangShellBuffer
from py_agent.interfaces.tui.transcript.lifecycle import (
    TranscriptScroll,
    refresh_tui_chrome,
    scroll_transcript,
    toggle_all_tools,
)
from py_agent.interfaces.tui.transcript.stream import TranscriptStreamController
from py_agent.protocol import AgentRuntime, SessionInfo, TurnPhase, request_cancel
from py_agent.protocol.runtime import CachedSessionInfo
lazy from py_agent.interfaces.tui.modals.queue_modal import QueueModal
lazy from py_agent.interfaces.tui.transcript.thinking_view import toggle_all_thinking

_SCROLL_SHORTCUTS = frozenset({"page_up", "page_down", "scroll_home", "scroll_end"})
CTRL_C_EXIT_WINDOW_SECONDS = 1.0


@dataclass(slots=True)
class ChromeTarget:
    """Target widgets and state rendered in PyApp's composer/footer chrome."""

    app: App[str | None]
    runtime: AgentRuntime | None
    settings: PySettings
    state: TuiSessionState
    stream: TranscriptStreamController


def is_immediate_exit_command(raw_input: str) -> bool:
    """Return True for `/quit` or `/exit` commands that need no live runtime."""
    parts = raw_input.strip().split()
    return len(parts) == 1 and parts[0].lower() in {"/quit", "/exit"}


def refresh_app_chrome(target: ChromeTarget, *, pending_count: int = 0) -> None:
    """Refresh chrome using live runtime info when attached, else settings-backed boot info."""
    info = (
        target.runtime.session_info(target.state.turn_state.session_id)
        if target.runtime is not None
        else SessionInfo(
            thread_id=target.state.turn_state.session_id,
            model=target.state.model,
            workspace=str(target.settings.resolved_workspace),
            skills_count=0,
            reasoning_effort=target.state.reasoning_label,
        )
    )
    refresh_tui_chrome(
        app=target.app,
        info=info,
        state=target.state,
        stream=target.stream,
        pending_count=pending_count,
    )
    if len(target.app.screen_stack) > 1:
        for screen in target.app.screen_stack:
            if isinstance(screen, QueueModal) and screen.is_mounted:
                screen.sync_queue()


def handle_preboot_shortcut(target: ChromeTarget, name: str) -> bool:
    """Handle non-cancel shortcuts that require no live runtime; return True if handled."""
    if name == "toggle_tools":
        toggle_all_tools(target.app, target.state, target.stream)
        return True
    if name == "toggle_thinking":
        toggle_all_thinking(target.app, target.state, target.stream, target.settings)
        return True
    if name in _SCROLL_SHORTCUTS:
        scroll_transcript(target.app.query_one("#transcript", TranscriptScroll), name)
        return True
    return False


def submit_bang_prompt(
    target: ChromeTarget,
    bang: BangShellBuffer,
    panels: PluginPanels,
    prompt: str,
    append_error: Callable[[str], None],
) -> None:
    """Execute a `!` shell prompt immediately, refreshing workspace panels only if local."""
    on_done = (
        None
        if target.runtime is None or isinstance(target.runtime.catalog, CachedSessionInfo)
        else lambda: target.app.call_later(panels.refresh_views, "py.workspace")
    )
    try:
        bang.submit(
            prompt,
            target.settings.resolved_workspace,
            target.app.query_one("#transcript", TranscriptScroll),
            on_done,
        )
    except ValueError as exc:
        append_error(str(exc))


def handle_ctrl_c(
    target: ChromeTarget,
    last_at: float | None,
    *,
    refresh_status: Callable[[], None],
) -> float | None:
    """Clear composer and staged override on first Ctrl+C; quit on double-tap."""
    now = time.monotonic()
    if last_at is not None and (now - last_at) <= CTRL_C_EXIT_WINDOW_SECONDS:
        target.app.exit(target.state.turn_state.session_id or None)
        return last_at
    target.app.query_one("#composer", Composer).clear_input()
    if clear_once(target.state):
        refresh_status()
    target.app.notify(
        f"Press {shortcut('app.clear')} again to quit", timeout=CTRL_C_EXIT_WINDOW_SECONDS
    )
    return now


def reset_session_buffers(
    target: ChromeTarget, bang: BangShellBuffer, panels: PluginPanels
) -> None:
    """Clear queued prompts, staged one-prompt override, shell buffer, and panels."""
    bang.clear_context()
    target.state.queued_prompts.clear()
    target.state.missed_steers = 0
    clear_once(target.state)
    target.stream.reset_session()
    target.state.select(target.state.model, target.stream)
    panels.reset()
    target.app.call_later(panels.refresh_views)


def cancel_active_turn(
    target: ChromeTarget,
    *,
    indicator: WorkingIndicator,
    append_notice: Callable[[str], None],
) -> bool:
    """Cancel a running turn, restore queued prompts to composer, and return True if cancelled."""
    if target.runtime is None or target.state.turn_state.phase != TurnPhase.RUNNING:
        return False
    if not target.runtime.cancel(target.state.turn_state.session_id):
        return False
    steering.handoff_steers(target.state)
    restored = steering.restore_queue_to_composer(target.app, target.state, discard_once=True)
    clear_once(target.state)
    target.state.turn_state = request_cancel(target.state.turn_state)
    indicator.set_phase("Cancelling")
    if restored > 0:
        noun = "prompt" if restored == 1 else "prompts"
        append_notice(f"Restored {restored} queued {noun} to the editor")
    return True
