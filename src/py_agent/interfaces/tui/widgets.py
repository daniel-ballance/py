"""Textual widgets for Py's AG-UI 1.0 transcript, composer, and status bar."""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ag_ui.core import ContentPart, TextPart
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.markup import escape as escape_markup
from textual.widgets import Collapsible, Markdown, Static
from textual.widgets.markdown import MarkdownStream

from py_agent.interfaces.tui.chrome import (
    FooterRenderData,
    WelcomeBanner,
    build_footer_content,
)
from py_agent.interfaces.tui.composer import Composer, format_paste_marker

__all__ = [
    "MAX_ACTIVITY_LINES",
    "MAX_RESULT_PREVIEW_CHARS",
    "AssistantMessageView",
    "Composer",
    "ReasoningCard",
    "StatusBar",
    "StatusSnapshot",
    "SystemNoticeCard",
    "ToolCallCard",
    "UserMessageCard",
    "WelcomeBanner",
    "format_paste_marker",
    "format_tool_args_markdown",
    "format_tool_result_content",
    "truncate_preview",
]

MAX_RESULT_PREVIEW_CHARS = 2400
MAX_ACTIVITY_LINES = 8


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


def format_tool_result_content(content: str | Sequence[ContentPart]) -> str:
    """Convert AG-UI 1.0 string or multimodal tool results into display text."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content:
        if isinstance(part, TextPart):
            parts.append(part.text)
        else:
            parts.append(f"[{part.type} attachment]")
    return "\n".join(parts)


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


def truncate_preview(content: str, limit: int = MAX_RESULT_PREVIEW_CHARS) -> str:
    """Truncate long tool output previews for terminal responsiveness."""
    if len(content) <= limit:
        return content
    omitted = len(content) - limit
    return f"{content[:limit]}\n… ({omitted} chars omitted)"


class UserMessageCard(Markdown):
    """Displays a user prompt rendered as Markdown in the transcript."""

    def __init__(self, prompt: str) -> None:
        self._prompt = prompt
        super().__init__(prompt, classes="user-card")

    @property
    def prompt(self) -> str:
        """Return the raw user prompt string rendered by this card."""
        return self._prompt


class SystemNoticeCard(Static):
    """Displays a slash-command result, status notice, or error."""

    def __init__(self, text: str, *, is_error: bool = False) -> None:
        css_class = "error-card" if is_error else "notice-card"
        super().__init__(text, classes=css_class, markup=False)


class AssistantMessageView(Vertical):
    """Streams assistant Markdown tokens smoothly via Textual MarkdownStream."""

    def __init__(self, initial_text: str = "") -> None:
        super().__init__(classes="assistant-view")
        self._markdown = Markdown(initial_text)
        self._stream: MarkdownStream | None = None
        self._buffer: list[str] = [initial_text] if len(initial_text) > 0 else []

    def compose(self) -> ComposeResult:
        """Yield the inner Markdown widget."""
        yield self._markdown

    async def append_delta(self, delta: str) -> None:
        """Append a streamed text chunk to the Markdown view."""
        self._buffer.append(delta)
        if not self._markdown.is_mounted:
            return
        if self._stream is None:
            self._stream = Markdown.get_stream(self._markdown)
        await self._stream.write(delta)

    async def finish(self) -> None:
        """Finalize the MarkdownStream cleanly."""
        if self._stream is not None:
            if self._markdown.is_mounted:
                await self._stream.stop()
            self._stream = None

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


class ToolCallCard(Collapsible):
    """Displays a live or hydrated tool invocation, nested CodeMode activity, and result."""

    def __init__(self, tool_name: str, tool_call_id: str, *, collapsed: bool = False) -> None:
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id
        self._started_at = time.monotonic()
        self._args_chunks: list[str] = []
        self._activity_lines: list[str] = []
        self._args_view = Markdown("_Streaming arguments…_")
        self._activity_view = Static("", markup=False)
        self._activity_view.display = False
        self._result_view = Static("", markup=False)
        super().__init__(
            self._args_view,
            self._activity_view,
            self._result_view,
            title=f"Tool: {escape_markup(tool_name)} (running…)",
            collapsed=collapsed,
            classes="tool-card",
        )

    def append_args(self, delta: str) -> None:
        """Accumulate streamed JSON argument fragments."""
        self._args_chunks.append(delta)

    async def finalize_args(self) -> None:
        """Render formatted tool arguments once argument streaming ends."""
        raw = "".join(self._args_chunks)
        await self._args_view.update(format_tool_args_markdown(self.tool_name, raw))

    def record_nested_activity(self, summary: str, status: str) -> None:
        """Append or update a nested CodeMode tool activity line in-place."""
        marker = "…" if status == "started" else "done"
        line = f"↳ {summary} [{marker}]"
        pending_line = f"↳ {summary} […]"
        if status == "finished" and pending_line in self._activity_lines:
            idx = len(self._activity_lines) - 1 - self._activity_lines[::-1].index(pending_line)
            self._activity_lines[idx] = line
        else:
            self._activity_lines.append(line)
        recent = self._activity_lines[-MAX_ACTIVITY_LINES:]
        self._activity_view.display = True
        self._activity_view.update("\n".join(recent))
        if status == "started":
            self.title = f"Tool: {escape_markup(self.tool_name)} ({escape_markup(summary)}…)"

    def set_result(self, content: str | Sequence[ContentPart]) -> None:
        """Display the tool result, elapsed time, and completed state styling."""
        rendered = format_tool_result_content(content)
        preview = truncate_preview(rendered)
        elapsed = time.monotonic() - self._started_at
        self._result_view.update(f"{preview}\nTook {elapsed:.1f}s")
        self.add_class("tool-done")
        self.title = f"Tool: {escape_markup(self.tool_name)} (done)"


class StatusBar(Static):
    """Two-line Pi-style status footer with workspace, badges, tokens, and model."""

    def __init__(self, plugin_items: tuple[Callable[[], str], ...] = ()) -> None:
        super().__init__("", id="status-bar", markup=False)
        self._plugin_items = plugin_items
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
        width = max(self.content_size.width, self.size.width - 4, 40)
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
            ),
            width=width,
        )
        self.update(footer)
