"""ACP title and unwrapped output projection for parent run_code calls."""

import json
from collections.abc import Mapping, Sequence

from acp.experimental.v2 import schema as acp

from py_agent.interfaces.acp.nested import content_text, result
from py_agent.plugins.recall_view import without_recall_echoes
from py_agent.plugins.tool_activity import CodeCall, output_digest

_MAX_TITLE_ARG = 160


def run_code_title(args: object) -> str:
    """Build a readable title from the first non-empty line of a run_code snippet."""
    code = args.get("code") if isinstance(args, Mapping) else None
    if isinstance(code, str):
        first = next((line.strip() for line in code.splitlines() if line.strip()), "")
        if first:
            return f"run_code {first[:_MAX_TITLE_ARG]}"
    return "run_code"


def _envelope(raw: str) -> dict[str, object] | None:
    """Parse only the exact JSON shapes CodeMode's make_tool_return produces."""
    try:
        parsed = json.loads(raw)
    except ValueError, RecursionError:
        return None
    if not isinstance(parsed, dict):
        return None
    if not parsed:
        return parsed
    output = parsed.get("output")
    named = set(parsed) <= {"output", "result"} and parsed.get("result", "") is not None
    return parsed if named and isinstance(output, str) and output else None


def _format_field(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return text.rstrip().lstrip("\n")


def _is_one_child_output(text: str, calls: Sequence[CodeCall]) -> bool:
    """Match the whole text to one child, allowing for the newline print adds."""
    candidates = {text, text.removesuffix("\n")}
    digests = {output_digest(item) for item in candidates}
    return any(
        row.clipped_digest in digests if row.clipped_digest else row.card_output in candidates
        for row in calls
    )


def _visible_output(raw: str, calls: Sequence[CodeCall]) -> str:
    wrapped = _envelope(raw) is not None
    text = without_recall_echoes(raw, calls)
    fields: dict[str, object] = json.loads(text) if wrapped and text else {"result": text}
    values = list(fields.values())
    if len(values) == 1 and isinstance(values[0], str) and _is_one_child_output(values[0], calls):
        return ""
    if not wrapped:
        return text
    return "\n".join(shown for value in values if (shown := _format_field(value)))


def run_code_result(
    call_id: str,
    content: object,
    calls: Sequence[CodeCall],
    *,
    error: str | None = None,
    failed: bool = False,
) -> acp.SessionToolCallUpdate:
    """Project run_code output without its JSON envelope.

    Output is left out only when all of it is what one child row in ``calls`` already shows, so a
    script's own results are never edited and a failure is never hidden.
    """
    is_failed = failed or error is not None
    text = _visible_output(error or content_text(content), () if is_failed else calls)
    if not text:
        return acp.SessionToolCallUpdate(
            tool_call_id=call_id, status="failed" if is_failed else "completed"
        )
    return result(call_id, text, failed=is_failed)
