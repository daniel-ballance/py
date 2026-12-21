"""Pi-inspired flat ToolCallCard for Code Mode, shell, and regular tool invocations."""

import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass

from ag_ui.core import ContentPart
from pydantic import ValidationError
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content
from textual.timer import Timer
from textual.widgets import Static

from py_agent.interfaces.tui.chrome.indicators import (
    MAX_RESULT_PREVIEW_CHARS,
    clean_shell_output,
    detect_tool_error,
    format_elapsed,
    highlight_python_code,
    parse_json_mapping,
    styled,
    truncate_preview,
)
from py_agent.interfaces.tui.tools.display import (
    ERROR_OUTCOMES,
    QUESTION_TOOLS,
    clean_tool_result,
    code_mode_text,
    humanize_activity,
    is_declined_answer,
    is_unapplied_result,
    recovery_footer_note,
    tool_footer_label,
)
from py_agent.interfaces.tui.tools.format import (
    build_header_content,
    format_tool_result_content,
    nested_edit_body,
    nested_edit_lines,
    render_edit_or_write,
    render_result_body,
    str_arg,
)
from py_agent.interfaces.tui.transcript.markdown_view import update_static
from py_agent.plugins import ToolHeaderRenderer, ToolRenderer
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, ACTIVITY_PANEL_CHANGE, PanelChange

MAX_ACTIVITY_LINES, MAX_COLLAPSED_ACTIVITIES, ELAPSED_TICK_SECONDS = 8, 4, 1.0


@dataclass(slots=True)
class _NestedActivity:
    summary: str
    status: str
    call_id: object
    diff: list[str]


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
        self._done = self._has_error = self._declined = self._unapplied = False
        self._expanded = not collapsed
        self._args_chunks: list[str] = []
        self._raw_args = self._full_result = ""
        self._parsed_args: dict[str, object] = {}
        self._activities: list[_NestedActivity] = []
        self._activity_lines: list[str] = []
        self._change: PanelChange | None = None
        self._elapsed_timer: Timer | None = None
        hdr = build_header_content(tool_name, "", expanded=self._expanded)
        self._header_view = Static(hdr, classes="tool-header", markup=False)
        self._activity_view = Static("", classes="tool-activity", markup=False)
        self._result_view = Static("", classes="tool-result", markup=False)
        self._change_view = Static("", classes="tool-activity", markup=False)
        self._change_view.display = self._activity_view.display = self._result_view.display = False
        foot = styled("Running…", "#565f89")
        self._footer_view = Static(foot, classes="tool-footer", markup=False)

    @property
    def title(self) -> str:
        """Return a concise status title describing this tool invocation."""
        return f"Tool: {self.tool_name} ({'done' if self._done else 'running…'})"

    def compose(self) -> ComposeResult:
        views = (self._header_view, self._activity_view, self._change_view, self._result_view)
        yield from (*views, self._footer_view)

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
        label = f"codemode · {elapsed}" if self.tool_name == "run_code" else f"Elapsed {elapsed}"
        update_static(self._footer_view, styled(label, "#565f89"))

    def append_args(self, delta: str) -> None:
        self._args_chunks.append(delta)

    def _header_content(self) -> Content:
        if self._custom_renderer is not None:
            custom = self._custom_renderer(self.tool_name, self._parsed_args)
            if custom is not None and len(custom) > 0:
                return styled(custom, "bold #7aa2f7")
        code_is_the_only_detail = len(self._activities) == 0
        nested_only = self.tool_name == "run_code" and not code_is_the_only_detail
        self.set_class(nested_only and not self._expanded, "nested-only")
        self._header_view.display = not (nested_only and not self._expanded)
        return build_header_content(
            self.tool_name,
            self._raw_args,
            expanded=self._expanded,
            code_preview=code_is_the_only_detail,
            parsed=self._parsed_args,
        )

    def _render_header(self) -> None:
        update_static(self._header_view, self._header_content())

    async def finalize_args(self) -> None:
        """Render the formatted tool header and any argument-driven diff or code preview."""
        self._raw_args = "".join(self._args_chunks)
        self._parsed_args = parse_json_mapping(self._raw_args)
        self._render_header()
        if self.tool_name in {"edit_file", "write_file"}:
            self._render_body()

    def record_nested_activity(
        self, summary: str, status: str, payload: Mapping[str, object] | None = None
    ) -> None:
        """Match repeated calls by ID, with summary fallback for older streams."""
        data = payload or {}
        call_id = data.get("toolCallId")
        status = "missing" if data.get("missing") is True else status
        diff = nested_edit_lines(data.get("edits")) if status == "finished" else []
        for entry in reversed(self._activities):
            matches = entry.call_id == call_id if call_id is not None else entry.summary == summary
            if matches and status in {"finished", "missing"} and entry.status == "started":
                entry.status, entry.diff = status, diff
                break
        else:
            self._activities.append(_NestedActivity(summary, status, call_id, diff))
        if len(self._activities) == 1 and self._raw_args:
            self._render_header()
        markers = {"finished": "✓", "missing": "✗"}
        self._activity_lines = [
            f"{markers.get(i.status, '▸')} {humanize_activity(i.summary)}" for i in self._activities
        ]
        self._render_activities()

    def _render_activities(self) -> None:
        if len(self._activities) == 0:
            return
        limit = MAX_ACTIVITY_LINES if self._expanded else MAX_COLLAPSED_ACTIVITIES
        shown = self._activities[-limit:]
        omitted = len(self._activities) - len(shown)
        rows: list[Content] = []
        if omitted > 0:
            rows.append(styled(f"… +{omitted} earlier calls", "#565f89"))
        for item in shown:
            label = humanize_activity(item.summary)
            if item.status == "finished":
                lead, colour = styled("✓ ", "#9ece6a"), "#c0caf5"
            elif self._done or item.status == "missing":
                lead, colour = styled("✗ ", "#565f89"), "#565f89"
            else:
                lead, colour = styled("▸ ", "#e0af68"), "#c0caf5"
            rows.append(Content.assemble(lead, styled(label, colour)))
            if item.diff:
                rows.append(nested_edit_body(item.diff, expanded=self._expanded))
        last = shown[-1]
        if (
            last.diff
            and self._full_result
            == f"Edited {humanize_activity(last.summary).removeprefix('edit ')}."
        ):
            self._result_view.display = self._expanded
        self._activity_view.display = True
        update_static(self._activity_view, Content("\n").join(rows))

    def set_result(
        self,
        content: str | Sequence[ContentPart],
        *,
        is_error: bool = False,
        metadata: Mapping[str, object] | None = None,
        replayed: bool = False,
        outcome: object = None,
    ) -> None:
        """Render the cleaned tool result and transition the card to its completed tint."""
        self._stop_elapsed_timer()
        rendered, exit_code = format_tool_result_content(content), None
        if self.tool_name == "shell":
            rendered, exit_code = clean_shell_output(rendered)
        elif self.tool_name == "run_code":
            rendered = code_mode_text(rendered)
        raw = rendered.rstrip().lstrip("\n")
        self._full_result, self._done = clean_tool_result(self.tool_name, raw), True
        shell_err = exit_code is not None and exit_code != 0
        non_shell_err = self.tool_name not in {"shell", *QUESTION_TOOLS} and detect_tool_error(raw)
        self._has_error = is_error or shell_err or non_shell_err or outcome in ERROR_OUTCOMES
        self._declined = self.tool_name in QUESTION_TOOLS and is_declined_answer(raw)
        self._unapplied = is_unapplied_result(outcome, metadata)
        with self.app.batch_update() if self.is_mounted else nullcontext():
            self._render_header()
            self._render_body()
            self._render_activities()
            if metadata is not None:
                self._restore_annotations(metadata)
            missing = any(item.status == "missing" for item in self._activities)
            neutral = not self._has_error and (
                outcome == "interrupted" or self._declined or missing
            )
            tone = "tool-neutral" if neutral else ("tool-error" if self._has_error else "tool-done")
            self.add_class(tone)
            footer = self._footer_text(exit_code if shell_err else None, replayed=replayed)
            update_static(self._footer_view, footer)
            self._footer_view.display = len(footer) > 0 and not self._declined
            if (note := recovery_footer_note(outcome, metadata)) is not None:
                self.append_footer_note(note)
                self._footer_view.display = not self._declined
            self._compact_result()
            self._render_change()

    def _footer_text(self, exit_code: int | None, *, replayed: bool) -> Content:
        status = f"Exit {exit_code}" if exit_code is not None else "Error"
        if replayed:
            return styled(status, "#f7768e") if self._has_error else Content("")
        elapsed = format_elapsed(time.monotonic() - self._started_at)
        if self._has_error:
            return styled(f"{status} · Took {elapsed}", "#f7768e")
        return styled(
            tool_footer_label(self.tool_name, elapsed=elapsed, declined=self._declined), "#565f89"
        )

    def _compact_result(self) -> None:
        r = self._custom_renderer
        if self._unapplied or self._change is not None or not isinstance(r, ToolRenderer):
            return
        if r.compact and (summary := r(self.tool_name, self._parsed_args)) is not None and summary:
            detail = "\n".join(filter(None, (self._raw_args, self._full_result)))
            self._change = PanelChange(summary=summary, detail=detail, compact=True)

    def _restore_annotations(self, metadata: Mapping[str, object]) -> None:
        summaries = metadata.get(ACTIVITY_CODE_MODE_TOOL)
        if isinstance(summaries, list):
            for summary in summaries:
                if isinstance(summary, str):
                    self.record_nested_activity(summary, "finished")
                elif isinstance(summary, dict) and isinstance(summary.get("summary"), str):
                    self.record_nested_activity(summary["summary"], "finished", summary)
        self.set_panel_change(metadata.get(ACTIVITY_PANEL_CHANGE))

    def set_panel_change(self, payload: object) -> None:
        """Keep the summary tied to this call even when the active panel has moved on."""
        if payload is None:
            return
        try:
            self._change = PanelChange.model_validate(payload)
        except ValidationError:
            return
        self._render_change()

    def _render_change(self) -> None:
        change = self._change
        if change is None or not self._done:
            return
        compact = change.compact and not self._has_error
        self.set_class(compact, "tool-compact")
        if compact:
            self.remove_class("nested-only")
            self._header_view.display = True
            marker = "▾" if self._expanded else "▸"
            update_static(self._header_view, styled(f"{marker} {change.summary}", "bold #7aa2f7"))
            self._footer_view.display = self._activity_view.display = False
            self._result_view.display = self._expanded
            update_static(self._result_view, Content(change.detail))
        else:
            self._change_view.display = True
            update_static(
                self._change_view,
                Content(change.summary + ("\n" + change.detail if self._expanded else "")),
            )

    def append_footer_note(self, note: str) -> None:
        """Append a subtle muted suffix to the tool card's footer line."""
        existing = str(self._footer_view.render())
        text = f"{existing} · {note}" if len(existing) > 0 else note
        update_static(self._footer_view, styled(text, "#565f89"))

    def set_expanded(self, *, expanded: bool) -> bool:
        """Set output mode and return the prior state for temporary expansion."""
        if (previous := self._expanded) != expanded:
            self._expanded = expanded
            self._render_header()
            self._render_body()
            self._render_activities()
            self._render_change()
        return previous

    def _render_body(self) -> None:
        exp, err, args = self._expanded, self._has_error, self._parsed_args
        skip = err or self._unapplied
        body = None if skip else render_edit_or_write(self.tool_name, args, expanded=exp)
        if body is None and len(self._full_result) > 0:
            p = str_arg(args, "path", "file_path")
            body = render_result_body(self.tool_name, self._full_result, p, expanded=exp, err=err)
        self._result_view.display = body is not None
        if body is not None:
            update_static(self._result_view, body)

    def on_click(self) -> None:
        if self._change or self._result_view.display or self.tool_name in {"run_code", "shell"}:
            self.set_expanded(expanded=not self._expanded)


__all__ = [
    "MAX_RESULT_PREVIEW_CHARS",
    "ToolCallCard",
    "format_tool_result_content",
    "highlight_python_code",
    "truncate_preview",
]
