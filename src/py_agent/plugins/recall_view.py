"""Bounded, public recall summaries shared by live events and saved tool groups."""

import json
import re
from collections.abc import Mapping, Sequence

from py_agent.plugins.tool_activity import CodeCall, output_digest

HISTORY = "search_conversation_history"
SEARCH = "search_work_log"
READ = "read_work_log"
RECALL_TOOLS = (HISTORY, SEARCH, READ)
_MAX_QUERY = 60
_POSITION = re.compile(r"^\[\d+\] ")
_TOOL = re.compile(r"^Tool(?: Call)? \[([^]]+)\]: (.*)", re.DOTALL)
_HEADER = re.compile(r"^\[[^\n]* \| hash:[^]]+\]\n")


def recall_title(name: str, args: Mapping[str, object]) -> str:
    if name == READ:
        return f"recall result #{args.get('seq')}"
    label = "recall" if name == HISTORY else "recall tools"
    query = " ".join(str(args.get("query") or "").split())
    if len(query) > _MAX_QUERY:
        query = query[:_MAX_QUERY] + "…"
    return f'{label} "{query}"' if query else label


def _count(number: int) -> str:
    return f"{number} match" if number == 1 else f"{number or 'no'} matches"


def _snippet(section: str) -> str:
    text = _POSITION.sub("", section.partition("\n")[2])
    tool = _TOOL.match(text)
    if tool is None:
        return text
    name, payload = tool.groups()
    if payload.startswith(("{", "[")):
        try:
            data = json.loads(payload)
        except ValueError, RecursionError:
            return name
        if isinstance(data, dict):
            for key in ("code", "output", "result", "text", "path", "command"):
                if isinstance(data.get(key), str):
                    return f"{name} · {data[key]}"
        return name
    return f"{name} · {payload}"


def recall_details(name: str, result: object) -> tuple[str, str]:
    if name == HISTORY:
        sections = str(result).partition("\n\n")[2]
        hits = sections.split("\n\n---\n\n") if sections else []
        return _count(len(hits)), "\n\n".join(_snippet(section) for section in hits)
    if not isinstance(result, dict):
        return "unavailable", ""
    if name == READ:
        return str(result.get("tool_name")), _HEADER.sub("", str(result.get("text", "")))
    rows = [
        f"#{hit['seq']} {hit['tool_name']} · {_HEADER.sub('', hit['excerpt']).strip()}"
        for hit in result["matches"]
    ]
    label = _count(len(rows))
    if result.get("unsearched_entries"):
        label += " · recent results only"
    return label, "\n\n".join(rows)


def _strip_prints(text: str, rows: Sequence[CodeCall]) -> str:
    """Match whole printed blocks by length and digest, including multi-line excerpts."""
    for row in rows:
        size = row.echo_chars
        if not size or row.tool_name not in RECALL_TOOLS:
            continue
        for start in reversed([m.start() for m in re.finditer(r"(?m)^", text)]):
            end = start + size
            if end > len(text) or text[end : end + 1] not in ("", "\n"):
                continue
            if output_digest(text[start:end]) == row.clipped_digest:
                text = text[:start] + text[end + 1 :]
    return text


def without_recall_echoes(raw: str, rows: Sequence[CodeCall]) -> str:
    """Remove exact echoes of returned and printed lookups. Preserve independent script output."""
    digests = {row.clipped_digest for row in rows if row.tool_name in RECALL_TOOLS}
    if not digests:
        return raw
    try:
        data = json.loads(raw)
    except ValueError, RecursionError:
        data = raw
    envelope = isinstance(data, dict) and set(data) <= {"output", "result", "error"}
    fields = data if envelope else {"result": data}
    kept = {}
    for key, original in fields.items():
        value = original
        if key == "error":
            kept[key] = value
            continue
        if output_digest(str(value).removesuffix("\n")) in digests:
            continue
        if key == "output" and isinstance(value, str):
            value = _strip_prints(value, rows)
        if isinstance(value, list):
            value = [item for item in value if output_digest(str(item)) not in digests]
        if value not in ("", []):
            kept[key] = value
    if not kept:
        return ""
    return json.dumps(kept, ensure_ascii=False) if kept != fields else raw
