"""One live and replay path for ordinary tool cards inside a quiet Code Mode group."""

import json
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext

from ag_ui.core import ContentPart
from pydantic import ValidationError
from textual.content import Content
from textual.events import Click

from py_agent.interfaces.tui.chrome.indicators import format_elapsed, highlight_python_code, styled
from py_agent.interfaces.tui.keys.hotkeys import shortcut
from py_agent.interfaces.tui.tools.card import ToolCallCard
from py_agent.interfaces.tui.tools.code_output import numbered_diff, script_output
from py_agent.interfaces.tui.tools.format import (
    format_tool_result_content,
    nested_edit_body,
    nested_edit_lines,
)
from py_agent.interfaces.tui.transcript.markdown_view import update_static
from py_agent.plugins import ToolHeaderRenderer, ToolRenderer
from py_agent.plugins.recall_view import RECALL_TOOLS
from py_agent.plugins.tool_activity import CODE_GROUP, MAX_CALL_OUTPUT, CodeCall, CodeGroup
from py_agent.protocol import ACTIVITY_PANEL_CHANGE

_VISIBLE_CALLS = 4
_VISIBLE_DURATION = 0.1


class NestedCard(ToolCallCard):
    """A normal tool card with a status marker and no redundant group timing."""

    def __init__(
        self, row: CodeCall, *, expanded: bool, renderer: ToolHeaderRenderer | None
    ) -> None:
        super().__init__(
            row.tool_name, row.tool_call_id, collapsed=not expanded, custom_renderer=renderer
        )
        self.row = row
        self.show_call(row)

    def show_call(self, row: CodeCall) -> None:
        self.row = row
        self._parsed_args = dict(row.card_args)
        self._raw_args = json.dumps(row.card_args)
        with self.app.batch_update() if self.is_mounted else nullcontext():
            if row.status == "started":
                self._render_header()
                self._footer_view.display = False
            else:
                self.set_result(
                    row.card_output,
                    is_error=row.missing or row.status == "failed",
                    outcome=row.status,
                    replayed=True,
                )
                if row.missing or str(self._footer_view.render()) == "Error":
                    self._footer_view.display = False
                if row.missing:
                    self.remove_class("tool-error")
                    self.add_class("tool-neutral")

    def _render_header(self) -> None:
        title = self._header_content()
        if not self.row.card_args and (
            self._custom_renderer is None or self.row.summary != f"{self.tool_name}()"
        ):
            title = styled(self.row.summary, "bold #7aa2f7")
        if not self._done:
            marker = styled("▸ ", "#e0af68")
        elif self.row.status == "interrupted":
            marker = styled("✗ ", "#7a83a9")
            first, separator, remainder = str(title).partition("\n")
            title = Content.assemble(
                first, styled(" · interrupted", "#a9b1d6"), separator + remainder
            )
        elif self._has_error:
            marker = styled("✗ ", "#f7768e")
        else:
            marker = styled("✓ ", "#9ece6a")
        heading = title if isinstance(title, Content) else Content(str(title))
        elapsed = self.row.elapsed
        if elapsed is not None and (elapsed >= _VISIBLE_DURATION or self._expanded):
            duration = format_elapsed(elapsed) if elapsed >= _VISIBLE_DURATION else "<0.1s"
            lines = heading.split()
            lines[0] += styled(f" · {duration}", "#7a83a9")
            heading = Content("\n").join(lines)
        update_static(self._header_view, Content.assemble(marker, heading))

    def _render_body(self) -> None:
        if self.row.status == "interrupted":
            return
        compact = (
            self.tool_name in ("read_file", *RECALL_TOOLS)
            and not self._expanded
            and not self._has_error
        )
        self.set_class(compact, "compact-read")
        if compact:
            self._result_view.display = False
            return
        if self.tool_name == "shell" and self._expanded and self._full_result:
            self._result_view.display = True
            update_static(self._result_view, Content(self._full_result[-MAX_CALL_OUTPUT:]))
            return
        if self.tool_name == "edit_file" and not self._has_error:
            body = numbered_diff(self.row.diff, expanded=self._expanded)
            if not body:
                body = nested_edit_body(nested_edit_lines(self.row.edits), expanded=self._expanded)
            if body:
                self._result_view.display = True
                update_static(self._result_view, body)
                return
        super()._render_body()

    def _render_change(self) -> None:
        super()._render_change()
        if self._change is not None and self._change.compact and not self._has_error:
            marker = "▾" if self._expanded else "▸"
            update_static(
                self._header_view,
                Content.assemble(
                    styled("✓ ", "#9ece6a"),
                    styled(f"{marker} {self._change.summary}", "bold #7aa2f7"),
                ),
            )

    def _compact_result(self) -> None:
        renderer = self._custom_renderer
        if isinstance(renderer, ToolRenderer) and renderer.compact and not self._has_error:
            self.add_class("tool-compact")
            self._result_view.display = self._expanded and bool(self._full_result)

    def on_click(self, event: Click | None = None) -> None:
        if event is not None:
            event.stop()
            event.prevent_default()
        self.set_expanded(expanded=not self._expanded)


class CodeModeCard(ToolCallCard):
    """Group nested calls by stable ID, retaining ordinary cards for older unstructured clients."""

    def __init__(
        self, key: str, *, expanded: bool, renderers: Mapping[str, ToolHeaderRenderer]
    ) -> None:
        super().__init__(
            "run_code", key, collapsed=not expanded, custom_renderer=renderers.get("run_code")
        )
        self._renderers = renderers
        self._rows: dict[str, CodeCall] = {}
        self._children_by_id: dict[str, NestedCard] = {}
        self._elapsed: float | None = None

    def record_nested_activity(
        self, summary: str, status: str, payload: Mapping[str, object] | None = None
    ) -> None:
        if payload is None or "parentCallId" not in payload:
            super().record_nested_activity(summary, status, payload)
            return
        try:
            row = CodeCall.model_validate(payload)
        except ValidationError:
            return
        self._rows[row.tool_call_id] = row
        with self.app.batch_update() if self.is_mounted else nullcontext():
            self._sync_children()
            self._render_header()

    def _sync_children(self) -> None:
        ordered = sorted(self._rows.values(), key=lambda item: item.order)
        shown = ordered if self._expanded else ordered[:_VISIBLE_CALLS]
        before = self._activity_view
        for row in reversed(shown):
            key = row.tool_call_id
            child = self._children_by_id.get(key)
            if child is None:
                child = NestedCard(
                    row, expanded=self._expanded, renderer=self._renderers.get(row.tool_name)
                )
                self._children_by_id[key] = child
                self.mount(child, before=before)
            elif child.row != row:
                child.show_call(row)
            before = child
        keys = {row.tool_call_id for row in shown}
        for key, child in self._children_by_id.items():
            visible = key in keys
            if child.display != visible:
                child.display = visible
        extra = len(ordered) - len(shown)
        if self._activity_view.display != (extra > 0):
            self._activity_view.display = extra > 0
        if extra:
            hidden = ordered[len(shown) :]
            failed = sum(row.status == "failed" or row.missing for row in hidden)
            note = f" · {failed} failed" if failed else ""
            update_static(
                self._activity_view,
                styled(
                    f"… +{extra} more calls{note} · {shortcut('app.tools.expand').lower()}",
                    "#7a83a9",
                ),
            )

    def _render_header(self) -> None:
        if not self._rows:
            super()._render_header()
            return
        self.add_class("split-group")
        self._header_view.display = True
        self._footer_view.display = False
        count = len(self._rows)
        noun = "call" if count == 1 else "calls"
        elapsed = (
            self._elapsed if self._elapsed is not None else time.monotonic() - self._started_at
        )
        action = "collapse" if self._expanded else "for code"
        key = shortcut("app.tools.expand").lower()
        heading = f"codemode · {count} {noun} · {format_elapsed(elapsed)} · {key} {action}"
        content = styled(heading, "#7a83a9")
        code = self._parsed_args.get("code")
        if self._expanded and isinstance(code, str):
            content = Content.assemble(content, "\n", highlight_python_code(code))
        update_static(self._header_view, content)

    def _render_change(self) -> None:
        if self._rows and self._change is not None and self._change.compact:
            if len(self._rows) == 1 and not self._has_error:
                child = next(iter(self._children_by_id.values()))
                child.set_panel_change(self._change)
                self._result_view.display = False
                return
            self._change = self._change.model_copy(update={"compact": False})
        super()._render_change()

    def _footer_text(self, exit_code: int | None, *, replayed: bool) -> Content:
        if not self._rows and self._elapsed is not None and not self._has_error:
            return styled(f"codemode · {format_elapsed(self._elapsed)}", "#565f89")
        return super()._footer_text(exit_code, replayed=replayed)

    def _tick_elapsed(self) -> None:
        if self._rows:
            self._render_header()
        else:
            super()._tick_elapsed()

    def set_expanded(self, *, expanded: bool) -> bool:
        previous = super().set_expanded(expanded=expanded)
        if self._rows:
            self._sync_children()
            for child in self._children_by_id.values():
                child.set_expanded(expanded=expanded)
        return previous

    def set_result(
        self,
        content: str | Sequence[ContentPart],
        *,
        is_error: bool = False,
        metadata: Mapping[str, object] | None = None,
        replayed: bool = False,
        outcome: object = None,
    ) -> None:
        data = metadata or {}
        if CODE_GROUP in data:
            try:
                group = CodeGroup.model_validate(data[CODE_GROUP])
            except ValidationError:
                pass
            else:
                self._elapsed = group.elapsed
                self._rows.update((row.tool_call_id, row) for row in group.calls)
        with self.app.batch_update() if self.is_mounted else nullcontext():
            if self._rows:
                for key, row in self._rows.items():
                    if row.status == "started":
                        self._rows[key] = row.model_copy(update={"status": "interrupted"})
                self._sync_children()
                metadata = {ACTIVITY_PANEL_CHANGE: data.get(ACTIVITY_PANEL_CHANGE)}
                if self._elapsed is None:
                    self._elapsed = time.monotonic() - self._started_at
                if outcome == "interrupted":
                    content = ""
                else:
                    content = script_output(
                        format_tool_result_content(content),
                        sorted(self._rows.values(), key=lambda item: item.order),
                    )
            super().set_result(
                content, is_error=is_error, metadata=metadata, replayed=replayed, outcome=outcome
            )
            if self._rows:
                self._footer_view.display = False

    def _render_body(self) -> None:
        super()._render_body()
        if self._rows and self._full_result:
            title = "Script error" if self._has_error else "Script output"
            body = Content(self._full_result) if self._expanded else self._result_view.content
            update_static(
                self._result_view,
                Content.assemble(
                    styled(title + "\n", "#7a83a9"),
                    body if isinstance(body, Content) else str(body),
                ),
            )


def tool_card(
    name: str, key: str, renderers: Mapping[str, ToolHeaderRenderer], *, expanded: bool
) -> ToolCallCard:
    if name == "run_code":
        return CodeModeCard(key, expanded=expanded, renderers=renderers)
    return ToolCallCard(name, key, collapsed=not expanded, custom_renderer=renderers.get(name))
