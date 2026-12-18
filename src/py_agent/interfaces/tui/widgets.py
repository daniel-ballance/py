"""Textual widgets for Py's AG-UI 1.0 transcript, composer, and status bar."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ag_ui.core import ContentPart, TextPart
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.markup import escape as escape_markup
from textual.message import Message
from textual.widgets import Collapsible, Markdown, Static, TextArea
from textual.widgets.markdown import MarkdownStream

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
    queued_count: int = 0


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


class UserMessageCard(Static):
    """Displays a user prompt in the transcript."""

    def __init__(self, prompt: str) -> None:
        super().__init__(f"> {prompt}", classes="user-card", markup=False)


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
        """Display the tool result and mark the card complete."""
        rendered = format_tool_result_content(content)
        preview = truncate_preview(rendered)
        self._result_view.update(f"Result:\n{preview}")
        self.title = f"Tool: {escape_markup(self.tool_name)} (done)"


class Composer(TextArea):
    """Multi-line prompt composer submitting on Enter and inserting newline on Shift+Enter."""

    class Submitted(Message):
        """Posted when the user submits a non-empty prompt."""

        def __init__(self, value: str) -> None:
            super().__init__()
            self.value = value

    def __init__(self) -> None:
        super().__init__(
            "",
            id="composer",
            placeholder=(
                "Message Py… (Enter send, Shift+Enter newline, Ctrl+P palette, /help commands)"
            ),
        )

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            content = self.text.strip()
            self.load_text("")
            if len(content) > 0:
                self.post_message(self.Submitted(content))
            return
        if event.key in {"shift+enter", "ctrl+j"}:
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        await super()._on_key(event)


COMPACT_THOUSAND = 1_000
COMPACT_MILLION = 1_000_000


def _format_token_count(count: int) -> str:
    if count >= COMPACT_MILLION:
        return f"{count / COMPACT_MILLION:.1f}m"
    if count >= COMPACT_THOUSAND:
        return f"{count / COMPACT_THOUSAND:.1f}k"
    return str(count)


class StatusBar(Static):
    """Bottom status strip displaying state, context, model, plugin badges, tokens, and thread."""

    def __init__(self, plugin_items: tuple[Callable[[], str], ...] = ()) -> None:
        super().__init__("", id="status-bar", markup=False)
        self._plugin_items = plugin_items

    def refresh_status(self, snapshot: StatusSnapshot) -> None:
        """Render current runtime state into the single-line status bar."""
        state_label = "running…" if snapshot.running else "idle"
        short_model = snapshot.model.rsplit(":", maxsplit=1)[-1]
        parts = [state_label]
        if snapshot.context_percent is not None:
            parts.append(f"ctx:{snapshot.context_percent}%")
        if snapshot.queued_count > 0:
            parts.append(f"queued:{snapshot.queued_count}")
        parts.append(f"model:{short_model}")
        for provider in self._plugin_items:
            extra = provider().strip()
            if len(extra) > 0:
                parts.append(extra)
        in_str = _format_token_count(snapshot.input_tokens)
        out_str = _format_token_count(snapshot.output_tokens)
        parts.extend(
            [
                f"tok:{in_str}/{out_str}",
                f"skills:{snapshot.skills_count}",
                snapshot.thread_id,
            ]
        )
        self.update(" | ".join(parts))
