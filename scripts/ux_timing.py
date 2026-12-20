"""Run the regular Py entry point and record timing and usage only, never message bodies."""

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from time import monotonic

from ag_ui.core import (
    ActivitySnapshotEvent,
    BaseEvent,
    RunFinishedEvent,
    TextMessageContentEvent,
    ToolCallArgsEvent,
)

from py_agent.bootstrap import cli
from py_agent.core.session import LocalRuntime
from py_agent.plugins.recall_view import RECALL_TOOLS
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, ACTIVITY_CONTEXT_USAGE, RunRequest


class TimedRuntime(LocalRuntime):
    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        start = monotonic()
        row: dict[str, object] = {"thread": request.thread_id}
        readings = []
        recalls = {}
        async for event in super().run_stream(request):
            elapsed = round(monotonic() - start, 3)
            if isinstance(event, (TextMessageContentEvent, ToolCallArgsEvent)):
                row.setdefault("first_token", elapsed)
            if isinstance(event, TextMessageContentEvent):
                row.setdefault("first_text", elapsed)
            if isinstance(event, RunFinishedEvent) and event.usage is not None:
                row["input"] = sum(item.input_tokens or 0 for item in event.usage)
                row["cached"] = sum(item.cached_input_tokens or 0 for item in event.usage)
                row["output"] = sum(item.output_tokens or 0 for item in event.usage)
            if isinstance(event, ActivitySnapshotEvent):
                if (
                    event.activity_type == ACTIVITY_CODE_MODE_TOOL
                    and event.content.get("status") == "finished"
                    and event.content.get("toolName") in RECALL_TOOLS
                ):
                    recalls[event.content.get("toolCallId")] = event.content.get("elapsed")
                if event.activity_type == ACTIVITY_CONTEXT_USAGE:
                    readings.append(event.content.get("usedTokens"))
                if (
                    event.activity_type == "py.compaction"
                    and event.content.get("status") == "finished"
                ):
                    row["compaction"] = (
                        "background" if event.content.get("background") else "inline"
                    )
            yield event
        if recalls:
            row["recall_seconds"] = list(recalls.values())
        row["usage"] = readings
        row["seconds"] = round(monotonic() - start, 3)
        await asyncio.to_thread(_write, row)


def _write(row: dict[str, object]) -> None:
    with _OUTPUT.open("a", encoding="utf-8") as log:
        print(json.dumps(row), file=log)


if __name__ == "__main__":
    _OUTPUT = Path(sys.argv.pop(1))
    vars(cli).update(LocalRuntime=TimedRuntime)
    sys.exit(cli.main())
