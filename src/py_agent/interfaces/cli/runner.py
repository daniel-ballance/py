"""Headless print and JSON-event CLI runner over AG-UI 1.0."""

import sys
from typing import TextIO

from ag_ui.core import (
    BaseEvent,
    RunErrorEvent,
    TextMessageContentEvent,
)

from py_agent.protocol import AgentRuntime, RunRequest


def _render_text_event(event: BaseEvent, stdout: TextIO, stderr: TextIO) -> tuple[bool, int]:
    """Render a single AG-UI event for human-readable print mode."""
    match event:
        case TextMessageContentEvent(delta=delta):
            stdout.write(delta)
            stdout.flush()
            return True, 0
        case RunErrorEvent(message=message):
            stderr.write(f"\nError: {message}\n")
            stderr.flush()
            return False, 1
        case _:
            return False, 0


async def run_headless(
    runtime: AgentRuntime,
    request: RunRequest,
    *,
    json_events: bool = False,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute one prompt via the AG-UI runtime and write text or JSONL events."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    wrote_text = False
    exit_code = 0

    async with runtime:
        async for event in runtime.run_stream(request):
            if json_events:
                out.write(event.model_dump_json(by_alias=True) + "\n")
                out.flush()
                if isinstance(event, RunErrorEvent):
                    exit_code = 1
                continue
            emitted, code = _render_text_event(event, out, err)
            wrote_text = wrote_text or emitted
            if code != 0:
                exit_code = code

    if not json_events and wrote_text:
        out.write("\n")
        out.flush()
    return exit_code
