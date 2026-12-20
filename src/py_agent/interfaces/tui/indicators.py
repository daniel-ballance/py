"""Animated working indicator, pending queue strip, and pure tool preview helpers."""

import difflib
import io
import json
import keyword
import re
import time
import tokenize
from collections.abc import Sequence
from pathlib import Path

from textual.content import Content, Span
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Static

from py_agent.interfaces.tui.hotkeys import shortcut

SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
SECONDS_PER_MINUTE, SPINNER_INTERVAL_SECONDS = 60.0, 0.08
MAX_QUEUE_PREVIEW_ITEMS, MAX_QUEUE_PREVIEW_CHARS, MAX_RESULT_PREVIEW_CHARS = 2, 72, 2400
_CODE_SUFFIX_RE = re.compile(r"^\.(?:json|toml|ya?ml|ba?sh|sh|zsh|[jt]sx?|rs|go|sql|t?css)$")
_GENERIC_TOKEN_RE = re.compile(
    r'(?P<c>(?://|#).*?$)|(?P<s>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<n>\b\d+(?:\.\d+)?\b)|(?P<k>\b(?:true|false|null|const|let|var|"
    r"function|return|import|export|from|type|interface|struct|fn|pub|if|else|for|while)\b)",
    re.MULTILINE,
)
_TOKEN_COLORS = {"c": "#565f89", "s": "#9ece6a", "n": "#ff9e64", "k": "#bb9af7"}
_DIFF_COLORS = {"+": "#9ece6a", "-": "#f7768e"}
_PY_COLORS = {tokenize.STRING: "#9ece6a", tokenize.NUMBER: "#ff9e64", tokenize.COMMENT: "#565f89"}


def styled(text: str, style: str) -> Content:
    """Wrap text in a single Textual Content span."""
    return Content(text, [Span(0, len(text), style)])


def format_elapsed(seconds: float) -> str:
    """Format an elapsed duration as e.g. '0.4s', '12.3s', or '1m 05s'."""
    clamped = max(0.0, seconds)
    if clamped >= SECONDS_PER_MINUTE:
        mins, secs = divmod(int(clamped), 60)
        return f"{mins}m {secs:02d}s"
    return f"{clamped:.1f}s"


def parse_json_mapping(raw: str) -> dict[str, object]:
    """Parse a JSON object string into a dict, returning an empty dict on failure."""
    stripped = raw.strip()
    if len(stripped) == 0:
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def truncate_preview(content: str, limit: int = MAX_RESULT_PREVIEW_CHARS) -> str:
    """Truncate long tool output previews for terminal responsiveness."""
    if len(content) <= limit:
        return content
    return f"{content[:limit]}\n… ({len(content) - limit} chars omitted)"


def clean_shell_output(raw: str) -> tuple[str, int | None]:
    """Strip Harness shell supervisor metadata lines and return (clean_output, exit_code)."""
    kept: list[str] = []
    exit_code: int | None = None
    for line in raw.splitlines():
        s = line.strip()
        is_sup = (s.startswith("PID:") and "(supervisor;" in s) or (
            s.startswith(("Output:", "Status:")) and ".pydantic-ai-harness/shell/" in s
        )
        if is_sup:
            continue
        if s.startswith("{") and '"exit_code"' in s:
            val = parse_json_mapping(s).get("exit_code")
            if isinstance(val, int) and not isinstance(val, bool):
                exit_code = val
                continue
        kept.append(line)
    return "\n".join(kept).rstrip().lstrip("\n"), exit_code


def unwrap_code_mode_output(raw: str) -> str:
    """Unwrap CodeMode JSON envelopes (`{"output": ..., "result": ...}`) into readable text."""
    stripped = raw.strip()
    if not stripped.startswith("{"):
        return raw
    parsed = parse_json_mapping(stripped)
    if len(parsed) == 0 or not (set(parsed) <= {"output", "result", "error"}):
        return raw
    parts: list[str] = []
    for key in ("output", "result", "error"):
        val = parsed.get(key)
        if val is None:
            continue
        text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, indent=2)
        cleaned = text.rstrip().lstrip("\n")
        if len(cleaned) > 0:
            if key == "error" and not cleaned.lower().startswith("error"):
                cleaned = f"Error: {cleaned}"
            parts.append(cleaned)
    return "\n".join(parts) if len(parts) > 0 else raw


def clip_preview_lines(
    lines: Sequence[str],
    max_lines: int,
    *,
    max_chars: int = 120,
    tail: bool = False,
) -> tuple[str, int, bool]:
    """Return `(rendered_text, omitted_lines, any_line_clipped)` for collapsed previews."""
    subset = lines[-max_lines:] if tail and len(lines) > max_lines else lines[:max_lines]
    omitted = max(0, len(lines) - len(subset))
    clipped_any = False
    out_lines: list[str] = []
    for line in subset:
        if len(line) > max_chars:
            out_lines.append(f"{line[: max_chars - 1]}…")
            clipped_any = True
        else:
            out_lines.append(line)
    return "\n".join(out_lines), omitted, clipped_any


def highlight_python_code(code: str) -> Content:
    """Apply lightweight Tokyo Night Python syntax highlighting without a dark inner box."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except tokenize.TokenError, IndentationError:
        return Content(code)
    offsets = [0]
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    spans: list[Span] = []
    for idx, tok in enumerate(tokens):
        color = _PY_COLORS.get(tok.type)
        if color is None and tok.type == tokenize.NAME:
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
            if keyword.iskeyword(tok.string) or tok.string in {"async", "await"}:
                color = "#bb9af7"
            elif nxt is not None and nxt.string == "(":
                color = "#7aa2f7"
        if color is None or tok.start[0] - 1 >= len(offsets) or tok.end[0] - 1 >= len(offsets):
            continue
        s_pos = offsets[tok.start[0] - 1] + tok.start[1]
        e_pos = offsets[tok.end[0] - 1] + tok.end[1]
        if e_pos > s_pos:
            spans.append(Span(s_pos, e_pos, color))
    return Content(code, spans)


def highlight_code_by_path(code: str, path: str) -> Content:
    """Apply Tokyo Night syntax highlighting based on the target file extension."""
    suffix = Path(path).suffix.lower()
    if suffix in {".py", ".pyi"}:
        return highlight_python_code(code)
    if _CODE_SUFFIX_RE.match(suffix) is None:
        return Content(code)
    spans = [
        Span(m.start(), m.end(), color)
        for m in _GENERIC_TOKEN_RE.finditer(code)
        if m.lastgroup is not None and (color := _TOKEN_COLORS.get(m.lastgroup)) is not None
    ]
    return Content(code, spans)


def highlight_diff(lines: Sequence[str]) -> Content:
    """Color literal unified diff lines from files or a runtime panel."""
    rows = [
        styled(
            line,
            "#565f89"
            if line.startswith(("+++", "---", "@@"))
            else _DIFF_COLORS.get(line[:1], "#565f89"),
        )
        for line in lines
    ]
    return Content("\n").join(rows)


def render_unified_diff(
    old_text: str, new_text: str, *, path: str = "", max_lines: int | None = None
) -> tuple[Content, int]:
    """Compute a Tokyo Night colored unified diff and return (content, total_diff_lines)."""
    label = path if len(path) > 0 else "file"
    sides = (label, label) if label.startswith("/") else (f"a/{label}", f"b/{label}")
    old_lines, new_lines = old_text.splitlines(), new_text.splitlines()
    raw = list(difflib.unified_diff(old_lines, new_lines, *sides, lineterm=""))
    total = len(raw)
    if total == 0:
        return Content(""), 0
    shown = raw[:max_lines] if max_lines is not None else raw
    body = highlight_diff(
        ["@@ line numbers unavailable @@" if line.startswith("@@") else line for line in shown]
    )
    if max_lines is not None and total > max_lines:
        hint = styled(
            f"\n… (+{total - max_lines} more lines · "
            f"{shortcut('app.tools.expand').lower()} to expand)",
            "#565f89",
        )
        return Content.assemble(body, hint), total
    return body, total


def detect_tool_error(text: str) -> bool:
    """Detect whether a non-shell tool output represents an error payload."""
    stripped = text.strip()
    if stripped.startswith(("Error:", "ERROR:", "Traceback")):
        return True
    if not stripped.startswith("{"):
        return False
    parsed = parse_json_mapping(stripped)
    err_val = parsed.get("error")
    has_err = err_val is not None and err_val is not False and err_val != ""
    return has_err or parsed.get("is_error") is True or parsed.get("ok") is False


class WorkingIndicator(Static):
    """Compact Braille spinner bar showing active phase, live elapsed time, and cancel hint."""

    can_focus = False

    interrupt_key = "esc"

    def __init__(self) -> None:
        super().__init__("", id="working-indicator", markup=False)
        self.display = False
        self._phase, self._started_at, self._frame_idx, self._running = "Working", 0.0, 0, False
        self._timer: Timer | None = None

    def on_mount(self) -> None:
        if self._running and self._timer is None:
            self._timer = self.set_interval(SPINNER_INTERVAL_SECONDS, self._tick)

    def on_unmount(self) -> None:
        self._stop_timer()

    def start(self, phase: str = "Working") -> None:
        """Show the indicator, reset the elapsed clock, and begin spinning."""
        self._stop_timer()
        self._phase, self._started_at, self._frame_idx = phase, time.monotonic(), 0
        self._running, self.display = True, True
        self._render_frame()
        if self.is_mounted:
            self._timer = self.set_interval(SPINNER_INTERVAL_SECONDS, self._tick)

    def set_phase(self, phase: str) -> None:
        """Update the displayed phase label without resetting elapsed time."""
        self._phase = phase
        if self._running:
            self._render_frame()

    def stop(self) -> None:
        """Stop spinning and hide the working indicator."""
        self._running, self.display = False, False
        self._stop_timer()

    def _stop_timer(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self) -> None:
        if not self._running:
            self._stop_timer()
            return
        self._frame_idx = (self._frame_idx + 1) % len(SPINNER_FRAMES)
        self._render_frame()

    def _render_frame(self) -> None:
        elapsed = format_elapsed(time.monotonic() - self._started_at)
        frame = SPINNER_FRAMES[self._frame_idx]
        s_frame = styled(f"{frame} ", "bold #7aa2f7")
        s_tail = styled(f" · {elapsed} ({self.interrupt_key} to cancel)", "#565f89")
        self.update(Content.assemble(s_frame, styled(self._phase, "#c0caf5"), s_tail), layout=False)


class PendingQueueStrip(Static):
    """Compact strip showing up to two queued follow-up prompt previews above the composer."""

    can_focus = False

    def __init__(self) -> None:
        super().__init__("", id="pending-queue-strip", markup=False)
        self.display = False

    def update_queue(
        self,
        queued: Sequence[tuple[object, str]],
        steering: Sequence[tuple[object, str]] = (),
        *,
        edit_key: str = "alt+up",
    ) -> None:
        """Hide when empty or display up to two clipped queued prompt previews."""
        visible = steering[:1] if queued else steering
        items = [*visible, *queued]
        if len(items) == 0:
            self.display = False
            self.update("")
            return
        rows: list[Content] = []
        for idx, (raw, display) in enumerate(items[:MAX_QUEUE_PREVIEW_ITEMS], start=1):
            chosen = " ".join((display if display.strip() else str(raw)).split())
            clipped = chosen if len(chosen) <= MAX_QUEUE_PREVIEW_CHARS else f"{chosen[:71]}…"
            label = "Steering · " if idx <= len(visible) else f"Queued #{idx - len(visible)}: "
            row = Content.assemble(styled(label, "bold #bb9af7"), styled(clipped, "#a9b1d6"))
            rows.append(row.truncate(self.content_size.width or 90, ellipsis=True))
        extra = len(steering) + len(queued) - MAX_QUEUE_PREVIEW_ITEMS
        hint = f"↳ {edit_key} to edit" if edit_key else "/queue to inspect"
        if extra > 0:
            hint = f"(+{extra} more) · {hint}"
        rows.append(styled(hint, "#565f89"))
        self.display = True
        self.update(Content("\n").join(rows))


class JumpToEndBar(Static):
    """Clickable Pi-style pill shown when scrolled up to jump back to the latest message."""

    can_focus = False

    class JumpRequested(Message):
        """Posted when the user clicks the Jump to latest pill."""

    def __init__(self) -> None:
        super().__init__(id="jump-to-end", markup=False)
        self.display = False

    def render(self) -> Content:
        key = shortcut("tui.altScreen.bottom").lower()
        return Content.assemble(
            styled("↓ Jump to latest ", "bold #7aa2f7"),
            styled(f"({key})", "#565f89"),
        )

    def on_click(self) -> None:
        """Request scrolling the transcript back to the bottom."""
        self.post_message(self.JumpRequested())
