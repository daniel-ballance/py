"""Pi-inspired flat ToolCallCard for Code Mode, shell, and regular tool invocations."""

import io
import json
import keyword
import time
import tokenize
from collections.abc import Sequence
from dataclasses import dataclass

from ag_ui.core import ContentPart, TextPart
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content, Span
from textual.widgets import Static

from py_agent.plugins import ToolHeaderRenderer

MAX_RESULT_PREVIEW_CHARS = 2400
MAX_RESULT_PREVIEW_LINES = 12
MAX_ACTIVITY_LINES = 8


@dataclass(slots=True)
class _NestedActivity:
    summary: str
    status: str
    started_at: float
    elapsed_ms: int | None = None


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


def truncate_preview(content: str, limit: int = MAX_RESULT_PREVIEW_CHARS) -> str:
    """Truncate long tool output previews for terminal responsiveness."""
    if len(content) <= limit:
        return content
    omitted = len(content) - limit
    return f"{content[:limit]}\n… ({omitted} chars omitted)"


def clean_shell_output(raw: str) -> tuple[str, int | None]:
    """Strip Harness shell supervisor metadata lines and return (clean_output, exit_code)."""
    kept: list[str] = []
    exit_code: int | None = None
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("PID:") and "(supervisor;" in stripped:
            continue
        if (
            stripped.startswith(("Output:", "Status:"))
            and ".pydantic-ai-harness/shell/" in stripped
        ):
            continue
        if stripped.startswith("{") and '"exit_code"' in stripped:
            parsed = _parse_exit_code_line(stripped)
            if parsed is not None:
                exit_code = parsed
                continue
        kept.append(line)
    return "\n".join(kept).strip(), exit_code


def _parse_exit_code_line(line: str) -> int | None:
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and isinstance(data.get("exit_code"), int):
        return data["exit_code"]
    return None


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    for line in text.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _token_color(tok: tokenize.TokenInfo, next_tok: tokenize.TokenInfo | None) -> str | None:
    if tok.type == tokenize.STRING:
        return "#9ece6a"
    if tok.type == tokenize.NUMBER:
        return "#ff9e64"
    if tok.type == tokenize.COMMENT:
        return "#565f89"
    if tok.type == tokenize.NAME:
        if keyword.iskeyword(tok.string) or tok.string in {"async", "await"}:
            return "#bb9af7"
        if next_tok is not None and next_tok.string == "(":
            return "#7aa2f7"
    return None


def highlight_python_code(code: str) -> Content:
    """Apply lightweight Tokyo Night Python syntax highlighting without a dark inner box."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError, IndentationError:
        return Content(code)
    offsets = _line_offsets(code)
    spans: list[Span] = []
    for idx, tok in enumerate(tokens):
        next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else None
        color = _token_color(tok, next_tok)
        if color is None:
            continue
        start_line, start_col = tok.start
        end_line, end_col = tok.end
        if start_line - 1 >= len(offsets) or end_line - 1 >= len(offsets):
            continue
        start_pos = offsets[start_line - 1] + start_col
        end_pos = offsets[end_line - 1] + end_col
        if end_pos > start_pos:
            spans.append(Span(start_pos, end_pos, color))
    return Content(code, spans)


def _parse_json_mapping(raw: str) -> dict[str, object]:
    stripped = raw.strip()
    if len(stripped) == 0:
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _format_inline_args(parsed: dict[str, object]) -> str:
    items = [f"{key}={json.dumps(val)}" for key, val in list(parsed.items())[:4]]
    return " ".join(items)


def _build_subagent_header(parsed: dict[str, object]) -> Content:
    agent_name = str(parsed["agent_name"]).strip()
    header = Content.assemble(
        Content("subagent ", [Span(0, 9, "bold #bb9af7")]),
        Content(agent_name, [Span(0, len(agent_name), "bold #7aa2f7")]),
    )
    task_text = parsed.get("task")
    if isinstance(task_text, str) and len(task_text.strip()) > 0:
        snippet = task_text.strip().splitlines()[0][:120]
        return Content.assemble(
            header, Content(f"\n{snippet}", [Span(0, len(snippet) + 1, "#a9b1d6")])
        )
    return header


def _build_header_content(tool_name: str, raw_args: str) -> Content:
    parsed = _parse_json_mapping(raw_args)
    if tool_name == "run_code":
        title = Content("codemode", [Span(0, 8, "bold #c0caf5")])
        if isinstance(parsed.get("code"), str):
            code = str(parsed["code"]).strip()
            return Content.assemble(title, Content("\n"), highlight_python_code(code))
        return title

    if tool_name == "shell" and isinstance(parsed.get("command"), str):
        cmd = str(parsed["command"]).strip()
        return Content.assemble(
            Content("$ ", [Span(0, 2, "bold #c0caf5")]),
            Content(cmd, [Span(0, len(cmd), "bold #c0caf5")]),
        )

    if tool_name == "delegate_task" and isinstance(parsed.get("agent_name"), str):
        return _build_subagent_header(parsed)

    title = Content(tool_name, [Span(0, len(tool_name), "bold #c0caf5")])
    if len(parsed) > 0:
        inline = f" {_format_inline_args(parsed)}"
        return Content.assemble(title, Content(inline, [Span(0, len(inline), "#a9b1d6")]))
    return title


class ToolCallCard(Vertical):
    """Flat Pi-style tool execution block for Code Mode, shell, and direct tools."""

    can_focus = False

    def __init__(
        self,
        tool_name: str,
        tool_call_id: str,
        *,
        collapsed: bool = False,
        custom_renderer: ToolHeaderRenderer | None = None,
    ) -> None:
        super().__init__(classes="tool-card")
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id
        self._collapsed = collapsed
        self._custom_renderer = custom_renderer
        self._started_at = time.monotonic()
        self._done = False
        self._args_chunks: list[str] = []
        self._activities: list[_NestedActivity] = []
        self._activity_lines: list[str] = []
        self._full_result = ""
        self._expanded = False

        self._header_view = Static(
            _build_header_content(tool_name, ""),
            classes="tool-header",
            markup=False,
        )
        self._activity_view = Static("", classes="tool-activity", markup=False)
        self._activity_view.display = False
        self._result_view = Static("", classes="tool-result", markup=False)
        self._result_view.display = False
        self._footer_view = Static(
            Content("Running…", [Span(0, 8, "#565f89")]),
            classes="tool-footer",
            markup=False,
        )

    @property
    def title(self) -> str:
        """Return a concise status title describing this tool invocation."""
        state = "done" if self._done else "running…"
        return f"Tool: {self.tool_name} ({state})"

    def compose(self) -> ComposeResult:
        """Compose the flat header, optional nested activity, result, and timing rows."""
        yield self._header_view
        yield self._activity_view
        yield self._result_view
        yield self._footer_view

    def append_args(self, delta: str) -> None:
        """Accumulate streamed JSON argument fragments."""
        self._args_chunks.append(delta)

    async def finalize_args(self) -> None:
        """Render the formatted tool header once argument streaming completes."""
        raw = "".join(self._args_chunks)
        if self._custom_renderer is not None:
            parsed = _parse_json_mapping(raw)
            custom = self._custom_renderer(self.tool_name, parsed)
            if custom is not None and len(custom) > 0:
                self._header_view.update(Content(custom, [Span(0, len(custom), "bold #7aa2f7")]))
                return
        self._header_view.update(_build_header_content(self.tool_name, raw))

    def record_nested_activity(self, summary: str, status: str) -> None:
        """Append or update a nested CodeMode tool activity line in-place with timing."""
        now = time.monotonic()
        if status == "finished":
            for entry in reversed(self._activities):
                if entry.summary == summary and entry.status == "started":
                    entry.status = "finished"
                    entry.elapsed_ms = max(0, round((now - entry.started_at) * 1000))
                    break
            else:
                self._activities.append(_NestedActivity(summary, "finished", now, 0))
        else:
            self._activities.append(_NestedActivity(summary, "started", now))

        self._activity_lines = [
            f"✓ {item.summary}" if item.status == "finished" else f"◐ {item.summary}"
            for item in self._activities
        ]
        self._render_activities()

    def _render_activities(self) -> None:
        recent = self._activities[-MAX_ACTIVITY_LINES:]
        pieces: list[Content] = []
        for idx, item in enumerate(recent):
            if idx > 0:
                pieces.append(Content("\n"))
            if item.status == "finished":
                pieces.append(Content("✓ ", [Span(0, 2, "#9ece6a")]))
                pieces.append(Content(item.summary, [Span(0, len(item.summary), "#a9b1d6")]))
                if item.elapsed_ms is not None:
                    ms_text = f" {item.elapsed_ms}ms"
                    pieces.append(Content(ms_text, [Span(0, len(ms_text), "#565f89")]))
            else:
                pieces.append(Content("◐ ", [Span(0, 2, "#e0af68")]))
                pieces.append(Content(item.summary, [Span(0, len(item.summary), "#c0caf5")]))
        self._activity_view.display = True
        self._activity_view.update(Content.assemble(*pieces))

    def set_result(self, content: str | Sequence[ContentPart]) -> None:
        """Render the cleaned tool result and transition the card to its completed tint."""
        rendered = format_tool_result_content(content)
        exit_code: int | None = None
        if self.tool_name == "shell":
            rendered, exit_code = clean_shell_output(rendered)
        self._full_result = rendered.strip()
        self._done = True

        if len(self._full_result) > 0:
            self._render_result()

        elapsed = time.monotonic() - self._started_at
        if exit_code is not None and exit_code != 0:
            self.add_class("tool-error")
            footer = f"Exit {exit_code} · Took {elapsed:.1f}s"
            self._footer_view.update(Content(footer, [Span(0, len(footer), "#f7768e")]))
            return

        self.add_class("tool-done")
        footer = f"Took {elapsed:.1f}s"
        self._footer_view.update(Content(footer, [Span(0, len(footer), "#565f89")]))

    def append_footer_note(self, note: str) -> None:
        """Append a subtle muted suffix to the tool card's footer line."""
        existing = str(self._footer_view.render())
        combined = f"{existing} · {note}" if len(existing) > 0 else note
        self._footer_view.update(Content(combined, [Span(0, len(combined), "#565f89")]))

    def _render_result(self) -> None:
        preview = truncate_preview(self._full_result)
        lines = preview.splitlines()
        if not self._expanded and len(lines) > MAX_RESULT_PREVIEW_LINES:
            shown = "\n".join(lines[:MAX_RESULT_PREVIEW_LINES])
            omitted = len(lines) - MAX_RESULT_PREVIEW_LINES
            display = f"{shown}\n… ({omitted} more lines — click to expand)"
        else:
            display = preview
        self._result_view.display = True
        self._result_view.update(display)

    def on_click(self) -> None:
        """Toggle expanded output when clicking a truncated tool result card."""
        if len(self._full_result.splitlines()) > MAX_RESULT_PREVIEW_LINES:
            self._expanded = not self._expanded
            self._render_result()
