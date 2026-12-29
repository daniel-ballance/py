"""Display a script's own output alongside public tool results without echoing them."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from textual.content import Content

from py_agent.interfaces.tui.chrome.indicators import styled, truncate_preview
from py_agent.interfaces.tui.keys.hotkeys import shortcut
from py_agent.interfaces.tui.tools.display import code_mode_text, strip_framework_text
from py_agent.interfaces.tui.tools.format import DIFF_COLLAPSED_LINES, with_hint
from py_agent.plugins.recall_view import without_recall_echoes
from py_agent.plugins.tool_activity import MAX_CALL_OUTPUT, CodeCall, output_digest

_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_REPEAT = "(shown above)"
_COLOURS = {"+": "#9ece6a", "-": "#f7768e"}


def numbered_diff(diff: str, *, expanded: bool) -> Content:
    """Use the applied patch's actual before/after coordinates, including disjoint hunks."""
    old = new = 0
    rows: list[Content] = []
    for line in diff.splitlines()[2:]:
        if match := _HUNK.match(line):
            old, new = int(match[1]), int(match[2])
        elif line.startswith((" ", "+", "-")):
            sign = line[0]
            if expanded or sign in _COLOURS:
                number = old if sign == "-" else new
                rows.append(
                    Content.assemble(
                        styled(f"{number:4} ", "#7a83a9"),
                        styled(line, _COLOURS.get(sign, "#a9b1d6")),
                    )
                )
            old += sign != "+"
            new += sign != "-"
    if not expanded and len(rows) > DIFF_COLLAPSED_LINES:
        omitted = len(rows) - DIFF_COLLAPSED_LINES
        noun = "line" if omitted == 1 else "lines"
        return with_hint(
            Content("\n").join(rows[:DIFF_COLLAPSED_LINES]),
            f"\n… {omitted} more {noun} · {shortcut('app.tools.expand').lower()}",
        )
    return Content("\n").join(rows)


def _without_blocks(text: str, results: Sequence[str]) -> str:
    """Leave out printed multi-line child output, keeping every line the script added itself."""
    for result in results:
        block = result.strip("\n")
        if "\n" in block:
            text = ("\n" + text + "\n").replace("\n" + block + "\n", "\n").strip("\n")
    return text


@dataclass(frozen=True)
class _Shown:
    """Child output already visible in the rows above the script output."""

    rows: Sequence[CodeCall]
    alone: bool

    def _digest_matches(self, text: str) -> bool:
        clipped = {row.clipped_digest for row in self.rows if row.clipped_digest}
        digests = {output_digest(text), output_digest(text.removesuffix("\n"))}
        return bool(clipped) and not clipped.isdisjoint(digests)

    def _outputs(self) -> list[str]:
        return [row.card_output for row in self.rows if row.card_output]

    def is_long_echo(self, value: object) -> bool:
        """Match output long enough that repeating it cannot be a coincidence."""
        if not isinstance(value, str):
            return False
        text = strip_framework_text(value)
        plain = {strip_framework_text(item) for item in self._outputs()}
        return ("\n" in text and text in plain) or self._digest_matches(value)

    def covers(self, value: object) -> bool:
        """Tell whether the rows already show all of a printed or returned value.

        A short match such as ``ok`` counts only when it is everything the script produced.
        """
        outputs = self._outputs()
        plain = [strip_framework_text(item) for item in outputs]
        if isinstance(value, (list, dict)):
            items = list(value.values()) if isinstance(value, dict) else value
            same = isinstance(value, list) and self.alone and value == outputs
            return bool(items) and (same or all(self.is_long_echo(item) for item in items))
        if not isinstance(value, str):
            return False
        text = strip_framework_text(value)
        whole = {*plain, "\n".join(plain), "\n\n".join(plain), str(outputs), str(tuple(outputs))}
        return self.is_long_echo(value) or (text in whole and (self.alone or "\n" in text))

    def trim(self, value: object) -> object:
        """Shorten repeats inside a value without dropping any key, item or line of its own."""
        if isinstance(value, str):
            return _without_blocks(value, self._outputs())
        if isinstance(value, dict):
            return {k: _REPEAT if self.is_long_echo(v) else v for k, v in value.items()}
        if isinstance(value, list):
            return [_REPEAT if self.is_long_echo(item) else item for item in value]
        return value


def _fields(raw: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"result": raw}
    envelope = isinstance(parsed, dict) and set(parsed) <= {"output", "result", "error"}
    return parsed if envelope else {"result": parsed}


def script_output(raw: str, calls: Sequence[CodeCall]) -> str:
    """Show what a script printed and returned without repeating the child output above it."""
    shown = _Shown(calls, alone=len(_fields(raw)) == 1)
    kept = {
        key: value if key == "error" else shown.trim(value)
        for key, value in _fields(without_recall_echoes(raw, calls)).items()
        if key == "error" or (value != "" and not shown.covers(value))
    }
    if not kept:
        return ""
    output = code_mode_text(json.dumps(kept, ensure_ascii=False))
    return truncate_preview(strip_framework_text(output), MAX_CALL_OUTPUT)
