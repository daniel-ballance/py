"""Pi-style flat dim-italic thinking block with hide/show toggle and zero-char cleanup."""

import re
from typing import Protocol

from textual.app import App
from textual.content import Content
from textual.timer import Timer
from textual.widgets import Static

from py_agent.config import PySettings, resolve_config_target, update_hide_thinking
from py_agent.interfaces.tui.chrome.indicators import styled
from py_agent.interfaces.tui.keys.hotkeys import shortcut
from py_agent.interfaces.tui.transcript.markdown_view import update_static

_HEADING = re.compile(r"^\*\*([^*\n]+)\*\*$", re.MULTILINE)
_THINKING_FRAME_SECONDS = 0.05


class _ThinkingState(Protocol):
    thinking_collapsed: bool


class _ThinkingStream(Protocol):
    default_thinking_collapsed: bool


class ThinkingBlock(Static):
    """Flat transparent Pi-style thinking display supporting inline prose or 1-line collapsed."""

    can_focus = False

    def __init__(self, initial_text: str = "", *, hidden: bool = False) -> None:
        super().__init__("", classes="thinking-block", markup=False)
        self._chunks: list[str] = [initial_text] if len(initial_text) > 0 else []
        self._done = len(initial_text) > 0
        self._hidden = hidden
        self._flush_timer: Timer | None = None
        self._refresh_view()

    def on_unmount(self) -> None:
        self._stop_flush_timer()

    def _stop_flush_timer(self) -> None:
        if self._flush_timer is not None:
            self._flush_timer.stop()
            self._flush_timer = None

    @property
    def full_text(self) -> str:
        """Return the accumulated reasoning text received so far."""
        return "".join(self._chunks)

    @property
    def hidden(self) -> bool:
        """Return True when this thinking block is collapsed to its 1-line summary."""
        return self._hidden

    def append_delta(self, delta: str) -> None:
        """Append a streamed reasoning text delta and batch mounted repaints per frame."""
        if len(delta) == 0:
            return
        self._chunks.append(delta)
        if self._hidden:
            return
        if not self.is_mounted:
            self._refresh_view()
            return
        if self._flush_timer is None:
            self._flush_timer = self.set_timer(_THINKING_FRAME_SECONDS, self._flush_view)

    def _flush_view(self) -> None:
        self._flush_timer = None
        self._refresh_view()

    def finish(self) -> None:
        """Mark the reasoning stream complete and refresh the display."""
        self._stop_flush_timer()
        self._done = True
        self._refresh_view()

    def set_hidden(self, *, hidden: bool) -> None:
        """Toggle between Pi-style 1-line collapsed label and inline dim-italic prose."""
        if self._hidden != hidden:
            self._stop_flush_timer()
            self._hidden = hidden
            self._refresh_view()

    def on_click(self) -> None:
        """Toggle visibility locally when the user clicks the thinking block."""
        self.set_hidden(hidden=not self._hidden)

    def _refresh_view(self) -> None:
        if self._hidden:
            label = "Thought" if self._done else "Thinking…"
            update_static(
                self,
                Content.assemble(
                    styled(label, "italic #6e779c"),
                    styled(f" ({shortcut('app.thinking.toggle').lower()} to show)", "#565f89"),
                ),
            )
            return
        text = self.full_text.strip()
        if len(text) == 0:
            update_static(self, styled("Thinking…", "italic #6e779c"))
            return
        update_static(self, styled(_HEADING.sub(r"\1", text), "italic #7a84a8"))


def set_thinking_hidden(
    app: App[str | None],
    state: _ThinkingState,
    stream: _ThinkingStream,
    settings: PySettings,
    *,
    hidden: bool,
) -> None:
    """Apply and persist hide/show thinking state across mounted and future ThinkingBlocks."""
    state.thinking_collapsed = hidden
    stream.default_thinking_collapsed = hidden
    for block in app.query(ThinkingBlock):
        block.set_hidden(hidden=hidden)
    target = resolve_config_target(settings.resolved_workspace, global_scope=True)
    update_hide_thinking(target, hidden=hidden)


def toggle_all_thinking(
    app: App[str | None],
    state: _ThinkingState,
    stream: _ThinkingStream,
    settings: PySettings,
) -> None:
    """Toggle hide/show state across all mounted and future ThinkingBlocks and persist it."""
    set_thinking_hidden(app, state, stream, settings, hidden=not state.thinking_collapsed)
    if not app.query(ThinkingBlock):
        message = "Thinking blocks hidden" if state.thinking_collapsed else "Thinking blocks shown"
        app.notify(message, timeout=1.5)
