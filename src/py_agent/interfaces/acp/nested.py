"""ACP rows for tool calls, including Code Mode children filled in from live-only input and output.

Saved Code Mode rows are narrow, so a replayed child shows less than the live row did.
"""

import json
from collections.abc import Mapping
from pathlib import Path

from acp.experimental.v2 import schema as acp
from ag_ui.core import TextPart
from pydantic import ValidationError

from py_agent.plugins.recall_view import HISTORY, READ, RECALL_TOOLS, SEARCH
from py_agent.plugins.tool_io import LiveCall

KINDS = {
    "read_file": "read",
    "write_file": "edit",
    "edit_file": "edit",
    HISTORY: "search",
    SEARCH: "search",
    READ: "read",
    "grep": "search",
    "list_files": "search",
    "shell": "execute",
    "run_code": "other",
    "web_search": "fetch",
    "web_fetch": "fetch",
}


def content_text(content: object) -> str:
    text = content if isinstance(content, str) else ""
    if isinstance(content, list):
        text = "\n".join(item.text for item in content if isinstance(item, TextPart))
    return text


def result(
    call_id: str, content: object, error: str | None = None, *, failed: bool = False
) -> acp.SessionToolCallUpdate:
    output = error or content_text(content)
    return acp.SessionToolCallUpdate(
        tool_call_id=call_id,
        status="failed" if error is not None or failed else "completed",
        raw_output=output or None,
        content=(
            [acp.ContentToolCallContent(content=acp.TextContentBlock(text=output))]
            if output
            else None
        ),
    )


def live_call(data: Mapping[str, object]) -> LiveCall | None:
    try:
        return LiveCall.model_validate(data)
    except ValidationError:
        return None


def _renamed(live: LiveCall | None, name: str) -> dict[str, str]:
    """Show the tool that actually ran, such as `server.tool` for an MCP call."""
    if live is None or live.name == name:
        return {}
    return {"name": live.name, "title": live.name}


def started(
    data: Mapping[str, object], name: str, title: str, root: Path, live: LiveCall | None
) -> acp.SessionToolCallUpdate:
    path = data.get("path")
    update = acp.SessionToolCallUpdate(
        locations=[acp.ToolCallLocation(path=str(root / path))] if isinstance(path, str) else [],
        tool_call_id=str(data["toolCallId"]),
        name=name,
        title=title,
        kind=KINDS.get(name, "other"),
        status="in_progress",
        raw_input=None if live is None else live.input,
    )
    return update.model_copy(update=_renamed(live, name))


def _content(live: LiveCall, output: object) -> list[acp.ContentToolCallContent]:
    text = output if isinstance(output, str) else ""
    if output is not None and not isinstance(output, str):
        text = json.dumps(output, ensure_ascii=False)
    lines = [line for line in (text, *live.notes) if line]
    blocks: list[acp.TextContentBlock | acp.ImageContentBlock] = (
        [acp.TextContentBlock(text="\n".join(lines))] if lines else []
    )
    blocks.extend(acp.ImageContentBlock(data=i.data, mime_type=i.mime_type) for i in live.images)
    return [acp.ContentToolCallContent(content=block) for block in blocks]


def finished(
    data: Mapping[str, object], name: str, title: str, live: LiveCall | None
) -> acp.SessionToolCallUpdate:
    key, failed = str(data["toolCallId"]), data.get("status") == "failed"
    if name in RECALL_TOOLS:
        update = result(key, data.get("cardOutput"), failed=failed)
        return update.model_copy(update={"title": title, "name": name, "kind": KINDS[name]})
    status = "failed" if failed else "completed"
    if live is None:
        return acp.SessionToolCallUpdate(tool_call_id=key, status=status)
    output = live.output if live.error is None else live.error
    update = acp.SessionToolCallUpdate(
        tool_call_id=key, status=status, raw_output=output, content=_content(live, output)
    )
    return update.model_copy(update=_renamed(live, name))
