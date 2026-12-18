"""Textual widgets for Py's AG-UI 1.0 transcript, composer, and status bar."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ag_ui.core import ContentPart, TextPart
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Collapsible, Markdown, Static, TextArea
from textual.widgets.markdown import MarkdownStream

MAX_RESULT_PREVIEW_CHARS = 2400


@dataclass(slots=True, frozen=True)
class StatusSnapshot:
    """Immutable view model rendered by the bottom StatusBar."""

    model: str
    thread_id: str
    running: bool
    input_tokens: int
    output_tokens: int
    skills_count: int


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

    def __init__(self) -> None:
        super().__init__(classes="assistant-view")
        self._markdown = Markdown("")
        self._stream: MarkdownStream | None = None
        self._buffer: list[str] = []

    def compose(self) -> ComposeResult:
        """Yield the inner Markdown widget."""
        yield self._markdown

    async def append_delta(self, delta: str) -> None:
        """Append a streamed text chunk to the Markdown view."""
        self._buffer.append(delta)
        if self._stream is None:
            self._stream = Markdown.get_stream(self._markdown)
        await self._stream.write(delta)

    async def finish(self) -> None:
        """Finalize the MarkdownStream cleanly."""
        if self._stream is not None:
            await self._stream.stop()
            self._stream = None

    @property
    def full_text(self) -> str:
        """Return the concatenated assistant text received so far."""
        return "".join(self._buffer)


class ReasoningCard(Collapsible):
    """Collapsible drawer displaying streamed model reasoning."""

    def __init__(self) -> None:
        self._body = Static("", markup=False)
        super().__init__(
            self._body,
            title="Reasoning (streaming…)",
            collapsed=True,
            classes="reasoning-card",
        )
        self._chunks: list[str] = []

    def append_delta(self, delta: str) -> None:
        """Append a reasoning delta to the drawer body."""
        self._chunks.append(delta)
        self._body.update("".join(self._chunks))

    def finish(self) -> None:
        """Mark reasoning complete in the collapsible header."""
        chars = sum(len(chunk) for chunk in self._chunks)
        self.title = f"Reasoning ({chars} chars)"


class ToolCallCard(Collapsible):
    """Displays a live tool invocation, formatted code/command, and result."""

    def __init__(self, tool_name: str, tool_call_id: str) -> None:
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id
        self._args_chunks: list[str] = []
        self._args_view = Markdown("_Streaming arguments…_")
        self._result_view = Static("", markup=False)
        super().__init__(
            self._args_view,
            self._result_view,
            title=f"Tool: {tool_name} (running…)",
            collapsed=False,
            classes="tool-card",
        )

    def append_args(self, delta: str) -> None:
        """Accumulate streamed JSON argument fragments."""
        self._args_chunks.append(delta)

    async def finalize_args(self) -> None:
        """Render formatted tool arguments once argument streaming ends."""
        raw = "".join(self._args_chunks)
        await self._args_view.update(format_tool_args_markdown(self.tool_name, raw))

    def set_result(self, content: str | Sequence[ContentPart]) -> None:
        """Display the tool result and mark the card complete."""
        rendered = format_tool_result_content(content)
        preview = truncate_preview(rendered)
        self._result_view.update(f"Result:\n{preview}")
        self.title = f"Tool: {self.tool_name} (done)"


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
            placeholder="Message Py… (Enter send, Shift+Enter newline, /help commands, Esc cancel)",
        )

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            content = self.text.strip()
            if len(content) > 0:
                self.load_text("")
                self.post_message(self.Submitted(content))
            return
        if event.key in {"shift+enter", "ctrl+j"}:
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        await super()._on_key(event)


class StatusBar(Static):
    """Bottom status strip displaying model, thread, state, token counts, and plugin items."""

    def __init__(self, plugin_items: tuple[Callable[[], str], ...] = ()) -> None:
        super().__init__("", id="status-bar")
        self._plugin_items = plugin_items

    def refresh_status(self, snapshot: StatusSnapshot) -> None:
        """Render current runtime state into the single-line status bar."""
        state_label = "running…" if snapshot.running else "idle"
        parts = [
            f"model:{snapshot.model}",
            f"thread:{snapshot.thread_id}",
            f"skills:{snapshot.skills_count}",
            f"tokens:{snapshot.input_tokens}in/{snapshot.output_tokens}out",
            state_label,
        ]
        for provider in self._plugin_items:
            extra = provider().strip()
            if len(extra) > 0:
                parts.append(extra)
        self.update("  |  ".join(parts))
