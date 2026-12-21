"""Display a script's own output alongside public tool results without echoing them."""

import json
import re
from collections.abc import Sequence

from textual.content import Content

from py_agent.interfaces.tui.chrome.indicators import styled, truncate_preview
from py_agent.interfaces.tui.keys.hotkeys import shortcut
from py_agent.interfaces.tui.tools.display import code_mode_text, strip_framework_text
from py_agent.interfaces.tui.tools.format import DIFF_COLLAPSED_LINES, with_hint
from py_agent.plugins.recall_view import without_recall_echoes
from py_agent.plugins.tool_activity import MAX_CALL_OUTPUT, CodeCall, output_digest

_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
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


def _unique_print(text: str, results: list[str]) -> str:
    """Remove exact whole echoes and repeated lines, keeping surrounding print output."""
    if text.rstrip() in {str(results), str(tuple(results)), "\n".join(results).rstrip()}:
        return ""
    for result in results:
        block = result.rstrip("\n")
        if block:
            text = ("\n" + text + "\n").replace("\n" + block + "\n", "\n").strip("\n")
    return text


def _without_echoes(
    value: list[object] | dict[str, object], echoes: set[str], clipped: set[str]
) -> list[object] | dict[str, object]:
    def keep(item: object) -> bool:
        return not isinstance(item, str) or (
            strip_framework_text(item) not in echoes
            and (not clipped or output_digest(item) not in clipped)
        )

    if isinstance(value, dict):
        return {name: item for name, item in value.items() if keep(item)}
    return [item for item in value if keep(item)]


def script_output(raw: str, calls: Sequence[CodeCall]) -> str:
    """Deduplicate individual printed and returned values, including joined reads."""
    raw = without_recall_echoes(raw, calls)
    clipped = {row.clipped_digest for row in calls if row.clipped_digest}
    if clipped and output_digest(raw) in clipped:
        return ""
    results = [row.card_output for row in calls if row.card_output]
    echoes = {strip_framework_text(item) for item in results}
    echoes.update(
        {
            "\n".join(strip_framework_text(item) for item in results),
            "\n\n".join(strip_framework_text(item) for item in results),
        }
    )
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = raw
    envelope = isinstance(parsed, dict) and set(parsed) <= {"output", "result", "error"}
    fields = parsed if envelope else {"result": parsed}
    kept = {}
    for key, original in fields.items():
        value = original
        if key == "output" and isinstance(value, str):
            value = _unique_print(value, results)
        if key == "result" and isinstance(value, (list, dict)):
            value = _without_echoes(value, echoes, clipped)
            if not value and original:
                continue
        if (
            key != "error"
            and isinstance(value, str)
            and (
                not value
                or strip_framework_text(value) in echoes
                or (
                    clipped
                    and output_digest(value.removesuffix("\n") if key == "output" else value)
                    in clipped
                )
            )
        ):
            continue
        kept[key] = value
    if not kept:
        return ""
    output = code_mode_text(json.dumps(kept, ensure_ascii=False))
    return truncate_preview(strip_framework_text(output), MAX_CALL_OUTPUT)
