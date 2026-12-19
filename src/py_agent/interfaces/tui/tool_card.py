"""Pi-inspired flat ToolCallCard for Code Mode, shell, and regular tool invocations."""

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass

from ag_ui.core import ContentPart, TextPart
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content
from textual.timer import Timer
from textual.widgets import Static

from py_agent.interfaces.tui.indicators import (
    MAX_RESULT_PREVIEW_CHARS,
    clean_shell_output,
    detect_tool_error,
    format_elapsed,
    highlight_code_by_path,
    highlight_python_code,
    parse_json_mapping,
    render_unified_diff,
    styled,
    truncate_preview,
)
from py_agent.plugins import ToolHeaderRenderer

MAX_RESULT_PREVIEW_LINES, MAX_ACTIVITY_LINES = 12, 8
MAX_INLINE_ARGS_CHARS, WRITE_PREVIEW_LINES = 100, 10
READ_PREVIEW_LINES, SHELL_TAIL_LINES, ELAPSED_TICK_SECONDS = 4, 8, 1.0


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
    return "\n".join(
        p.text if isinstance(p, TextPart) else f"[{p.type} attachment]" for p in content
    )


def _str_arg(parsed: dict[str, object], *keys: str) -> str:
    for key in keys:
        if isinstance((val := parsed.get(key)), str) and len(val.strip()) > 0:
            return val.strip()
    return ""


def _line_range(parsed: dict[str, object]) -> str:
    keys = ("start_line", "end_line", "offset", "limit")
    nums = {k: v for k in keys if isinstance((v := parsed.get(k)), int) and not isinstance(v, bool)}
    if "start_line" in nums:
        s, e = nums["start_line"], nums.get("end_line")
        return f":{s}-{e}" if e is not None else f":{s}"
    if "offset" in nums:
        o, lim = nums["offset"], nums.get("limit")
        return f":{o}-{o + lim - 1}" if lim is not None else f":{o}"
    return ""


def _verb_target(verb: str, target: str) -> Content:
    if len(target) == 0:
        return styled(verb, "bold #c0caf5")
    return Content.assemble(styled(f"{verb} ", "bold #c0caf5"), styled(target, "bold #7aa2f7"))


def _fs_header(tool_name: str, parsed: dict[str, object]) -> Content | None:
    if tool_name in {"edit_file", "write_file"}:
        verb = "edit" if tool_name == "edit_file" else "write"
        return _verb_target(verb, _str_arg(parsed, "path", "file_path"))
    if tool_name == "read_file":
        return _verb_target("read", f"{_str_arg(parsed, 'path', 'file_path')}{_line_range(parsed)}")
    if tool_name == "list_files":
        return _verb_target("list", _str_arg(parsed, "path", "directory", "glob") or ".")
    if tool_name != "grep":
        return None
    pat = _str_arg(parsed, "pattern", "query", "regex")
    tgt = _str_arg(parsed, "path", "directory", "glob")
    if len(pat) == 0:
        return _verb_target("grep", tgt)
    parts = [styled("grep ", "bold #c0caf5"), styled(f"/{pat}/", "#e0af68")]
    if len(tgt) > 0:
        parts.extend([styled(" in ", "#565f89"), styled(tgt, "bold #7aa2f7")])
    return Content.assemble(*parts)


def _build_header_content(tool_name: str, raw_args: str) -> Content:
    parsed = parse_json_mapping(raw_args)
    if (fs_hdr := _fs_header(tool_name, parsed)) is not None:
        return fs_hdr
    if tool_name == "run_code":
        title, code = styled("codemode", "bold #c0caf5"), parsed.get("code")
        out = (
            Content.assemble(title, Content("\n"), highlight_python_code(code.strip()))
            if isinstance(code, str)
            else title
        )
    elif tool_name == "shell" and isinstance(parsed.get("command"), str):
        out = styled(f"$ {str(parsed['command']).strip()}", "bold #c0caf5")
    elif tool_name == "delegate_task" and isinstance(parsed.get("agent_name"), str):
        agent = str(parsed["agent_name"]).strip()
        hdr = Content.assemble(styled("subagent ", "bold #bb9af7"), styled(agent, "bold #7aa2f7"))
        task = parsed.get("task")
        if isinstance(task, str) and len(task.strip()) > 0:
            out = Content.assemble(
                hdr, styled(f"\n{task.strip().splitlines()[0][:120]}", "#a9b1d6")
            )
        else:
            out = hdr
    elif len(parsed) == 0:
        out = styled(tool_name, "bold #c0caf5")
    else:
        items = [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in list(parsed.items())[:4]]
        joined = " ".join(items)
        clipped = joined if len(joined) <= MAX_INLINE_ARGS_CHARS else f"{joined[:99]}…"
        out = Content.assemble(styled(tool_name, "bold #c0caf5"), styled(f" {clipped}", "#a9b1d6"))
    return out


def _with_hint(body: Content, hint: str) -> Content:
    return Content.assemble(body, styled(hint, "#565f89"))


def _render_edit_or_write(
    tool_name: str, parsed: dict[str, object], *, expanded: bool
) -> Content | None:
    path, result = _str_arg(parsed, "path", "file_path"), None
    if tool_name == "edit_file":
        pairs = (("old_string", "new_string"), ("target", "replacement"), ("old_text", "new_text"))
        for old_k, new_k in pairs:
            old_v, new_v = parsed.get(old_k), parsed.get(new_k)
            if isinstance(old_v, str) and isinstance(new_v, str):
                limit = None if expanded else MAX_RESULT_PREVIEW_LINES
                diff, total = render_unified_diff(old_v, new_v, path=path, max_lines=limit)
                if total > 0:
                    hint = f"\n({total} lines · ctrl+o to collapse)"
                    show_hint = expanded and total > MAX_RESULT_PREVIEW_LINES
                    result = _with_hint(diff, hint) if show_hint else diff
                break
    elif tool_name == "write_file" and isinstance(parsed.get("content"), str):
        raw = str(parsed["content"])
        lines = raw.splitlines()
        total = len(lines)
        if not expanded and total > WRITE_PREVIEW_LINES:
            code = highlight_code_by_path("\n".join(lines[:WRITE_PREVIEW_LINES]), path)
            omitted = total - WRITE_PREVIEW_LINES
            result = _with_hint(
                code, f"\n(+{omitted} more lines, {total} total · ctrl+o to expand)"
            )
        else:
            code = highlight_code_by_path(truncate_preview(raw, MAX_RESULT_PREVIEW_CHARS), path)
            hint = f"\n({total} lines · ctrl+o to collapse)"
            result = _with_hint(code, hint) if total > WRITE_PREVIEW_LINES else code
    return result


def _render_result_body(
    tool_name: str, full_result: str, path: str, *, expanded: bool, err: bool
) -> Content:
    lines = full_result.splitlines()
    preview = truncate_preview(full_result, MAX_RESULT_PREVIEW_CHARS)
    total = len(lines)
    if tool_name == "shell" and total > SHELL_TAIL_LINES:
        if expanded:
            out = _with_hint(Content(preview), f"\n({total} lines · ctrl+o to collapse)")
        else:
            omitted = total - SHELL_TAIL_LINES
            head = styled(f"… {omitted} earlier lines · ctrl+o to expand\n", "#565f89")
            out = Content.assemble(head, Content("\n".join(lines[-SHELL_TAIL_LINES:])))
    elif tool_name == "read_file" and not err:
        unit = "line" if total == 1 else "lines"
        if expanded:
            code = highlight_code_by_path(preview, path)
            out = _with_hint(code, f"\n({total} {unit} · ctrl+o to collapse)")
        else:
            pfx = "… " if total > READ_PREVIEW_LINES else ""
            shown = Content("\n".join(lines[:READ_PREVIEW_LINES]))
            out = _with_hint(shown, f"\n{pfx}({total} {unit} · ctrl+o to expand)")
    else:
        p_lines = preview.splitlines()
        if len(p_lines) <= MAX_RESULT_PREVIEW_LINES:
            out = Content(preview)
        elif expanded:
            out = _with_hint(Content(preview), f"\n({len(p_lines)} lines · ctrl+o to collapse)")
        else:
            omitted = len(p_lines) - MAX_RESULT_PREVIEW_LINES
            shown = Content("\n".join(p_lines[:MAX_RESULT_PREVIEW_LINES]))
            out = _with_hint(shown, f"\n… ({omitted} more lines · ctrl+o to expand)")
    return out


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
        self.tool_name, self.tool_call_id = tool_name, tool_call_id
        self._custom_renderer, self._started_at = custom_renderer, time.monotonic()
        self._done, self._has_error, self._expanded = False, False, not collapsed
        self._args_chunks: list[str] = []
        self._parsed_args: dict[str, object] = {}
        self._activities: list[_NestedActivity] = []
        self._activity_lines: list[str] = []
        self._full_result = ""
        self._elapsed_timer: Timer | None = None
        hdr, init_foot = _build_header_content(tool_name, ""), styled("Running…", "#565f89")
        self._header_view = Static(hdr, classes="tool-header", markup=False)
        self._activity_view = Static("", classes="tool-activity", markup=False)
        self._result_view = Static("", classes="tool-result", markup=False)
        self._activity_view.display, self._result_view.display = False, False
        self._footer_view = Static(init_foot, classes="tool-footer", markup=False)

    @property
    def title(self) -> str:
        """Return a concise status title describing this tool invocation."""
        return f"Tool: {self.tool_name} ({'done' if self._done else 'running…'})"

    def compose(self) -> ComposeResult:
        yield from (self._header_view, self._activity_view, self._result_view, self._footer_view)

    def on_mount(self) -> None:
        if not self._done and self._elapsed_timer is None:
            self._elapsed_timer = self.set_interval(ELAPSED_TICK_SECONDS, self._tick_elapsed)

    def on_unmount(self) -> None:
        self._stop_elapsed_timer()

    def _stop_elapsed_timer(self) -> None:
        if self._elapsed_timer is not None:
            self._elapsed_timer.stop()
            self._elapsed_timer = None

    def _tick_elapsed(self) -> None:
        if self._done:
            self._stop_elapsed_timer()
            return
        elapsed = format_elapsed(time.monotonic() - self._started_at)
        self._footer_view.update(styled(f"Elapsed {elapsed}", "#565f89"))

    def append_args(self, delta: str) -> None:
        self._args_chunks.append(delta)

    async def finalize_args(self) -> None:
        """Render the formatted tool header and any argument-driven diff or code preview."""
        raw = "".join(self._args_chunks)
        self._parsed_args = parse_json_mapping(raw)
        if self._custom_renderer is not None:
            custom = self._custom_renderer(self.tool_name, self._parsed_args)
            if custom is not None and len(custom) > 0:
                self._header_view.update(styled(custom, "bold #7aa2f7"))
                return
        self._header_view.update(_build_header_content(self.tool_name, raw))
        if self.tool_name in {"edit_file", "write_file"}:
            self._render_body()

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
            f"{'✓' if i.status == 'finished' else '◐'} {i.summary}" for i in self._activities
        ]
        self._render_activities()

    def _render_activities(self) -> None:
        rows: list[Content] = []
        for item in self._activities[-MAX_ACTIVITY_LINES:]:
            done = item.status == "finished"
            lead = styled("✓ ", "#9ece6a") if done else styled("◐ ", "#e0af68")
            row = Content.assemble(lead, styled(item.summary, "#a9b1d6" if done else "#c0caf5"))
            ms = item.elapsed_ms
            rows.append(_with_hint(row, f" {ms}ms") if done and ms is not None else row)
        self._activity_view.display = True
        self._activity_view.update(Content("\n").join(rows))

    def set_result(self, content: str | Sequence[ContentPart], *, is_error: bool = False) -> None:
        """Render the cleaned tool result and transition the card to its completed tint."""
        self._stop_elapsed_timer()
        rendered, exit_code = format_tool_result_content(content), None
        if self.tool_name == "shell":
            rendered, exit_code = clean_shell_output(rendered)
        self._full_result, self._done = rendered.strip(), True
        shell_err = exit_code is not None and exit_code != 0
        non_shell_err = self.tool_name != "shell" and detect_tool_error(self._full_result)
        self._has_error = is_error or shell_err or non_shell_err
        self._render_body()
        elapsed = format_elapsed(time.monotonic() - self._started_at)
        self.add_class("tool-error" if self._has_error else "tool-done")
        if self._has_error:
            msg = f"Exit {exit_code} · Took {elapsed}" if shell_err else f"Error · Took {elapsed}"
            self._footer_view.update(styled(msg, "#f7768e"))
        else:
            self._footer_view.update(styled(f"Took {elapsed}", "#565f89"))

    def append_footer_note(self, note: str) -> None:
        """Append a subtle muted suffix to the tool card's footer line."""
        existing = str(self._footer_view.render())
        text = f"{existing} · {note}" if len(existing) > 0 else note
        self._footer_view.update(styled(text, "#565f89"))

    def set_expanded(self, *, expanded: bool) -> None:
        """Globally or locally set expanded output mode and re-render the body."""
        if self._expanded != expanded:
            self._expanded = expanded
            self._render_body()

    def _render_body(self) -> None:
        exp, err, args = self._expanded, self._has_error, self._parsed_args
        body = None if err else _render_edit_or_write(self.tool_name, args, expanded=exp)
        if body is None and len(self._full_result) > 0:
            p = _str_arg(args, "path", "file_path")
            body = _render_result_body(self.tool_name, self._full_result, p, expanded=exp, err=err)
        if body is not None:
            self._result_view.display = True
            self._result_view.update(body)

    def on_click(self) -> None:
        if self._result_view.display:
            self.set_expanded(expanded=not self._expanded)
