"""Collect per-script public activity in dispatch order and bound previews across the group."""

import re
from dataclasses import dataclass, field
from time import monotonic

from pydantic_ai.messages import ToolCallPart, ToolReturn, ToolReturnPart

from py_agent.plugins.recall_view import RECALL_TOOLS, recall_details
from py_agent.plugins.tool_activity import (
    CODE_GROUP,
    MAX_CALL_OUTPUT,
    MAX_GROUP_OUTPUT,
    CodeCall,
    CodeGroup,
    output_digest,
)

_ALLOWED = {
    "read_file": ("path", "offset", "limit", "start_line", "end_line"),
    "edit_file": ("path",),
    "write_file": ("path",),
    "grep": ("pattern", "path", "glob"),
    "list_files": ("path", "glob"),
    "list_directory": ("path",),
    "file_info": ("path",),
    "shell": ("command",),
}
_MAX_ARG = 512
_EXIT = re.compile(r'"exit_code":\s*(-?\d+)\s*}\s*$')


def public_args(call: ToolCallPart) -> dict[str, str | int]:
    """Expose only known scalar arguments of public, first-party tools."""
    name, args = call.tool_name, call.args
    kind = None if name == "shell" else f"file_system.{name}"
    if call.tool_kind != kind or not isinstance(args, dict):
        return {}
    if name in {"list_files", "list_directory"} and not args:
        return {"path": "."}
    return {
        key: value[:_MAX_ARG] if isinstance(value, str) else value
        for key in _ALLOWED.get(name, ())
        if isinstance(value := args.get(key), (str, int))
    }


def missing_path(kind: object, path: object, result: object) -> bool:
    return (
        kind in ("file_system.read_file", "file_system.file_info")
        and result == f"Path not found: {path}"
    )


def edit_pairs(args: object) -> list[dict[str, str]]:
    """Expose only replacement text from public filesystem edits."""
    if not isinstance(args, dict):
        return []
    edits = args.get("replacements")
    return [
        {"old_text": part["old_text"], "new_text": part["new_text"]}
        for part in (edits if isinstance(edits, list) else [args])
        if isinstance(part, dict)
        and isinstance(part.get("old_text"), str)
        and isinstance(part.get("new_text"), str)
    ]


@dataclass
class Script:
    """Run-local collection. The limit covers output, writes and edit patches together."""

    started: float = field(default_factory=monotonic)
    calls: dict[str, CodeCall] = field(default_factory=dict)
    remaining: int = MAX_GROUP_OUTPUT

    def _take(self, text: str, *, tail: bool = False) -> str:
        length = min(self.remaining, MAX_CALL_OUTPUT, len(text))
        self.remaining -= length
        if length == len(text):
            return text
        if not length:
            return "… output limit reached"
        if tail:
            return "… earlier output omitted\n" + text[-length:]
        return text[:length] + "\n… later output omitted"

    def fail(self, row: CodeCall, error: Exception) -> None:
        row.status = "failed"
        if row.card_args:
            row.card_output = self._take(str(error)[:_MAX_ARG])

    def finish(self, row: CodeCall, call: ToolCallPart, result: object, diff: str) -> None:
        row.status = "finished"
        value = result.return_value if isinstance(result, ToolReturn) else result
        if row.tool_name in RECALL_TOOLS:
            detail, body = recall_details(row.tool_name, value)
            row.summary += f" · {detail}"
            row.card_output = self._take(body)
            row.clipped_digest = output_digest(str(value))
            row.echo_chars = len(str(value))
        if isinstance(value, str) and row.card_args:
            if (
                row.tool_name == "shell"
                and (match := _EXIT.search(value)) is not None
                and match[1] != "0"
            ):
                row.status = "failed"
            row.card_output = self._take(value, tail=row.tool_name == "shell")
            if row.card_output != value:
                row.clipped_digest = output_digest(value)
        row.missing = missing_path(call.tool_kind, row.card_args.get("path"), value)
        if call.tool_kind == "file_system.edit_file":
            row.diff = self._take(diff)
            edits = edit_pairs(call.args)
            size = sum(len(pair["old_text"]) + len(pair["new_text"]) for pair in edits)
            if size <= min(self.remaining, MAX_CALL_OUTPUT):
                row.edits = edits
                self.remaining -= size
        if call.tool_kind == "file_system.write_file" and isinstance(call.args, dict):
            row.card_args["content"] = self._take(str(call.args.get("content", "")))

    def attach_diff(self, key: str, diff: str) -> CodeCall | None:
        """Attach a patch whose event reached listeners after the edit already returned."""
        row = self.calls.get(key)
        if row is None or row.status != "finished" or row.diff:
            return None
        row.diff = self._take(diff)
        return row

    def group(self, *, interrupted: bool) -> dict[str, object]:
        rows = sorted(self.calls.values(), key=lambda r: r.order)
        for row in rows:
            if row.status == "started":
                row.status = "interrupted" if interrupted else "failed"
        group = CodeGroup(calls=rows, elapsed=round(monotonic() - self.started, 1))
        return group.model_dump()

    def annotate(self, part: ToolReturnPart) -> None:
        metadata = part.metadata if isinstance(part.metadata, dict) else {}
        part.metadata = {
            **metadata,
            CODE_GROUP: self.group(interrupted=part.outcome == "interrupted"),
        }
