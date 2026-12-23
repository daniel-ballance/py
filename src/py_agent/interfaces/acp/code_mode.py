"""ACP title and unwrapped output projection for parent run_code calls."""

import json
from collections.abc import Mapping, Sequence

from acp.experimental.v2 import schema as acp

from py_agent.interfaces.acp.nested import content_text, result
from py_agent.plugins.recall_view import RECALL_TOOLS, without_recall_echoes
from py_agent.plugins.tool_activity import CodeCall, output_digest

_MAX_TITLE_ARG = 160
_MIN_SUBBLOCK_ECHO_CHARS = 24


def run_code_title(args: object) -> str:
    """Build a readable title from the first non-empty line of a run_code snippet."""
    code = args.get("code") if isinstance(args, Mapping) else None
    if isinstance(code, str):
        first = next((line.strip() for line in code.splitlines() if line.strip()), "")
        if first:
            return f"run_code {first[:_MAX_TITLE_ARG]}"
    return "run_code"


def _parse_json(raw: str) -> tuple[bool, object]:
    stripped = raw.strip()
    if not stripped or not stripped.startswith(("{", "[")):
        return False, None
    try:
        return True, json.loads(stripped)
    except ValueError, RecursionError:
        return False, None


def _is_harness_envelope(parsed: object) -> bool:
    """Match only the exact JSON shapes CodeMode's make_tool_return produces."""
    if not isinstance(parsed, Mapping):
        return False
    keys = set(parsed)
    if not keys:
        return True
    if keys == {"output"}:
        return isinstance(parsed.get("output"), str)
    if keys == {"output", "result"}:
        return isinstance(parsed.get("output"), str) and parsed.get("result") is not None
    return False


def _strip_child_prints(text: str, results: Sequence[str]) -> str:
    for item in results:
        block = item.rstrip("\n")
        if "\n" not in block and len(block) < _MIN_SUBBLOCK_ECHO_CHARS:
            continue
        padded = "\n" + text + "\n"
        fallback = "\n" + block + "\n"
        needle = "\n" + item + "\n" if item.endswith("\n") else fallback
        if needle in padded:
            text = padded.replace(needle, "\n", 1).removeprefix("\n").removesuffix("\n")
        elif fallback in padded:
            text = padded.replace(fallback, "\n", 1).removeprefix("\n").removesuffix("\n")
    return text


def _is_child_echo(value: object, echoes: set[str], clipped: set[str], *, strip_nl: bool) -> bool:
    if not isinstance(value, str) or not value:
        return False
    candidate = value.removesuffix("\n") if strip_nl else value
    if candidate in echoes or candidate.rstrip() in echoes:
        return True
    if not clipped:
        return False
    return output_digest(value) in clipped or (strip_nl and output_digest(candidate) in clipped)


def _drop_container_echoes(
    value: list[object] | dict[str, object], echoes: set[str], clipped: set[str]
) -> list[object] | dict[str, object]:
    if isinstance(value, dict):
        return {
            k: v for k, v in value.items() if not _is_child_echo(v, echoes, clipped, strip_nl=False)
        }
    return [v for v in value if not _is_child_echo(v, echoes, clipped, strip_nl=False)]


def _format_field(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return text.rstrip().lstrip("\n")


def _unwrap_envelope(
    parsed: Mapping[str, object],
    results: Sequence[str],
    echoes: set[str],
    clipped: set[str],
) -> str:
    parts: list[str] = []
    for key in ("output", "result"):
        if key not in parsed or parsed[key] is None:
            continue
        value = parsed[key]
        if key == "output" and isinstance(value, str):
            if _is_child_echo(value, echoes, clipped, strip_nl=True):
                continue
            value = _strip_child_prints(value, results)
            if _is_child_echo(value, echoes, clipped, strip_nl=True):
                continue
        elif key == "result" and isinstance(value, (list, dict)):
            filtered = _drop_container_echoes(value, echoes, clipped)
            if not filtered and value:
                continue
            value = filtered
        elif key == "result" and _is_child_echo(value, echoes, clipped, strip_nl=False):
            continue
        if formatted := _format_field(value):
            parts.append(formatted)
    return "\n".join(parts)


def _unwrap_text(raw: str, calls: Sequence[CodeCall]) -> str:
    is_orig_json, orig_parsed = _parse_json(raw)
    was_envelope = is_orig_json and _is_harness_envelope(orig_parsed)
    recalls = [row for row in calls if row.tool_name in RECALL_TOOLS]
    cleaned = without_recall_echoes(raw, recalls)
    if not cleaned:
        return ""
    child_calls = [row for row in calls if row.tool_name not in RECALL_TOOLS]
    results = [row.card_output for row in child_calls if row.card_output.strip("\n")]
    clipped = {row.clipped_digest for row in child_calls if row.clipped_digest}
    echoes = set(results) | {item.rstrip() for item in results}
    if results:
        echoes.update(
            {
                str(results),
                str(tuple(results)),
                "\n".join(results).rstrip(),
                "\n\n".join(results).rstrip(),
            }
        )
    if _is_child_echo(cleaned, echoes, clipped, strip_nl=False):
        return ""
    is_json, parsed = _parse_json(cleaned)
    if was_envelope and is_json and isinstance(parsed, Mapping):
        return _unwrap_envelope(parsed, results, echoes, clipped) if parsed else ""
    if is_json and isinstance(parsed, (list, dict)) and (echoes or clipped):
        filtered = _drop_container_echoes(parsed, echoes, clipped)
        if not filtered and parsed:
            return ""
        if filtered != parsed:
            return json.dumps(filtered, ensure_ascii=False, indent=2)
    return cleaned


def run_code_result(
    call_id: str,
    content: object,
    calls: Sequence[CodeCall],
    *,
    error: str | None = None,
    failed: bool = False,
) -> acp.SessionToolCallUpdate:
    """Project parent run_code output without raw JSON envelopes or duplicate child echoes."""
    raw = error or content_text(content)
    unwrapped = _unwrap_text(raw, calls)
    is_failed = failed or error is not None
    if not unwrapped:
        return acp.SessionToolCallUpdate(
            tool_call_id=call_id, status="failed" if is_failed else "completed"
        )
    return result(call_id, unwrapped, failed=is_failed)
