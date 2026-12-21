"""Textual widgets for Py's AG-UI 1.0 transcript, composer, tool cards, and status bar."""

import json
from collections.abc import Callable

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content
from textual.timer import Timer
from textual.widgets import Collapsible, Markdown, Static
from textual.widgets.markdown import MarkdownStream

from py_agent.interfaces.tui.chrome import (
    FooterRenderData,
    WelcomeBanner,
    build_footer_content,
)
from py_agent.interfaces.tui.composer import Composer, format_paste_marker
from py_agent.interfaces.tui.markdown_view import PyMarkdown, add_osc8_links, update_static
from py_agent.interfaces.tui.slash_menu import SlashCommandMenu, SlashCommandSpec
from py_agent.interfaces.tui.tool_card import (
    MAX_ACTIVITY_LINES,
    MAX_RESULT_PREVIEW_CHARS,
    ToolCallCard,
    clean_shell_output,
    format_tool_result_content,
    highlight_python_code,
    truncate_preview,
)

__all__ = [
    "MAX_ACTIVITY_LINES",
    "MAX_RESULT_PREVIEW_CHARS",
    "AssistantMessageView",
    "Composer",
    "PyMarkdown",
    "ReasoningCard",
    "SlashCommandMenu",
    "SlashCommandSpec",
    "StatusBar",
    "StatusSnapshot",
    "SystemNoticeCard",
    "ToolCallCard",
    "UserMessageCard",
    "WelcomeBanner",
    "add_osc8_links",
    "clean_shell_output",
    "format_paste_marker",
    "format_tool_args_markdown",
    "format_tool_result_content",
    "highlight_python_code",
    "truncate_preview",
]

from dataclasses import dataclass

STREAM_FRAME_SECONDS = 0.05


@dataclass(slots=True, frozen=True)
class StatusSnapshot:
    """Immutable view model rendered by the bottom StatusBar."""

    model: str
    thread_id: str
    running: bool
    input_tokens: int
    output_tokens: int
    skills_count: int
    context_percent: int | None = None
    context_fraction: float | None = None
    context_window_tokens: int | None = None
    cached_input_tokens: int = 0
    queued_count: int = 0
    workspace: str = ""
    reasoning: str = ""
    session_cost_usd: float | None = None


def format_tool_args_markdown(tool_name: str, raw_args: str) -> str:
    """Format streamed tool arguments into readable Markdown."""
    stripped = raw_args.strip()
    if len(stripped) == 0:
        return "_No arguments_"
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return f"```json\n{stripped}\n```"
    if isinstance(parsed, dict):
        if tool_name == "run_code" and isinstance(parsed.get("code"), str):
            return f"```python\n{parsed['code']}\n```"
        if tool_name == "shell" and isinstance(parsed.get("command"), str):
            return f"```bash\n{parsed['command']}\n```"
    pretty = json.dumps(parsed, indent=2)
    return f"```json\n{pretty}\n```"


class UserMessageCard(PyMarkdown):
    """Displays a user prompt rendered as Markdown with OSC 8 hyperlinks."""

    can_focus = False

    def __init__(self, prompt: str) -> None:
        self._prompt = prompt
        super().__init__(prompt, classes="user-card")

    @property
    def prompt(self) -> str:
        """Return the raw user prompt string rendered by this card."""
        return self._prompt


class SystemNoticeCard(Static):
    """Displays a slash-command result, status notice, or error."""

    can_focus = False

    def __init__(self, text: str, *, is_error: bool = False) -> None:
        css_class = "error-card" if is_error else "notice-card"
        super().__init__(text, classes=css_class, markup=False)


def _stat_lines(value: str, width: int) -> list[str]:
    if value.startswith(("/", "~/")):
        lines = []
        while Content(value).cell_length > width:
            piece = Content(value).truncate(width).plain
            cut = piece.rfind("/") + 1
            stop = cut if cut > 1 else len(piece)
            lines.append(value[:stop])
            value = value[stop:]
        return [*lines, value]
    return [part.plain.rstrip() for part in Content(value).wrap(width)]


class SessionStatsCard(SystemNoticeCard):
    """Reflow long session values under their first cell after each terminal resize."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self._stats = text.splitlines()

    def on_resize(self) -> None:
        rows = []
        width = self.content_size.width
        for line in self._stats:
            _, sep, value = line.partition(": ")
            column = len(line) - len(value.lstrip()) if sep else len(line) - len(line.lstrip())
            if not 0 < column < width - 1:
                rows.append(line)
                continue
            prefix = line[:column]
            for part in _stat_lines(line[column:], width - column):
                rows.append(prefix + part)
                prefix = " " * column
        self.update("\n".join(rows))


class AssistantMessageView(Vertical):
    """Streams assistant Markdown tokens smoothly with OSC 8 link upgrades.

    Deltas reach the Markdown widget at most once per `STREAM_FRAME_SECONDS`. Textual reparses
    the last block on each append. PyMarkdown reuses rows in simple lists and quotes.
    """

    can_focus = False

    def __init__(self, initial_text: str = "") -> None:
        super().__init__(classes="assistant-view")
        self._markdown = PyMarkdown(initial_text)
        self._stream: MarkdownStream | None = None
        self._buffer: list[str] = [initial_text] if len(initial_text) > 0 else []
        self._unsent: list[str] = []
        self._flush_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        """Yield the inner PyMarkdown widget."""
        yield self._markdown

    async def append_delta(self, delta: str) -> None:
        """Queue a streamed text chunk for the next frame of the Markdown view."""
        if not delta:
            return
        self._buffer.append(delta)
        if not self._markdown.is_mounted:
            return
        self._unsent.append(delta)
        if self._flush_timer is None:
            self._flush_timer = self.set_timer(STREAM_FRAME_SECONDS, self._flush)

    async def _flush(self) -> None:
        self._flush_timer = None
        text, self._unsent = "".join(self._unsent), []
        if self._stream is None:
            self._stream = Markdown.get_stream(self._markdown)
        await self._stream.write(text)

    async def finish(self) -> None:
        """Write any queued text, finalize the stream, and give rendered links OSC 8 spans."""
        if self._flush_timer is not None:
            self._flush_timer.stop()
            await self._flush()
        if self._stream is not None:
            if self._markdown.is_mounted:
                await self._stream.stop()
            self._stream = None
        if self._markdown.is_mounted:
            self._markdown.refresh_links()

    @property
    def full_text(self) -> str:
        """Return the concatenated assistant text received so far."""
        return "".join(self._buffer)


class ReasoningCard(Collapsible):
    """Collapsible drawer displaying streamed model reasoning."""

    def __init__(self, initial_text: str = "") -> None:
        self._body = Static(initial_text, markup=False)
        title = (
            f"Reasoning ({len(initial_text)} chars)"
            if len(initial_text) > 0
            else "Reasoning (streaming…)"
        )
        super().__init__(
            self._body,
            title=title,
            collapsed=True,
            classes="reasoning-card",
        )
        self._chunks: list[str] = [initial_text] if len(initial_text) > 0 else []

    def append_delta(self, delta: str) -> None:
        """Append a reasoning delta to the drawer body."""
        self._chunks.append(delta)
        self._body.update("".join(self._chunks))

    def finish(self) -> None:
        """Mark reasoning complete in the collapsible header."""
        chars = sum(len(chunk) for chunk in self._chunks)
        self.title = f"Reasoning ({chars} chars)"


class StatusBar(Static):
    """Two-line Pi-style status footer with workspace, badges, tokens, and model."""

    can_focus = False

    def __init__(
        self,
        plugin_items: tuple[Callable[[], str], ...] = (),
        *,
        plugin_status: Callable[[], str] = str,
        plugin_cost: Callable[[], float] = float,
    ) -> None:
        super().__init__("", id="status-bar", markup=False)
        self._plugin_items = plugin_items
        self._plugin_status = plugin_status
        self._plugin_cost = plugin_cost
        self._last_snapshot: StatusSnapshot | None = None

    def on_resize(self) -> None:
        """Re-align the left and right footer columns when terminal width changes."""
        if self._last_snapshot is not None:
            self.refresh_status(self._last_snapshot)

    def refresh_status(self, snapshot: StatusSnapshot) -> None:
        """Render current runtime state into the two-line status footer."""
        self._last_snapshot = snapshot
        badges = tuple(
            extra for provider in self._plugin_items if len(extra := provider().strip()) > 0
        )
        outer_w = self.outer_size.width or (self.app.size.width if self.is_mounted else 0)
        width = max(outer_w - self.styles.gutter.width, outer_w - 4, 40)
        fallback_fraction = (
            snapshot.context_percent / 100.0 if snapshot.context_percent is not None else None
        )
        fraction = (
            snapshot.context_fraction
            if snapshot.context_fraction is not None
            else fallback_fraction
        )
        footer = build_footer_content(
            FooterRenderData(
                workspace=snapshot.workspace,
                model=snapshot.model,
                reasoning=snapshot.reasoning,
                thread_id=snapshot.thread_id,
                running=snapshot.running,
                input_tokens=snapshot.input_tokens,
                output_tokens=snapshot.output_tokens,
                cached_input_tokens=snapshot.cached_input_tokens,
                context_fraction=fraction,
                context_window_tokens=snapshot.context_window_tokens,
                queued_count=snapshot.queued_count,
                plugin_badges=badges,
                status=self._plugin_status(),
                cost_usd=(snapshot.session_cost_usd or 0.0) + self._plugin_cost(),
            ),
            width=width,
        )
        update_static(self, footer)
