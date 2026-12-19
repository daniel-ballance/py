"""Headless print and JSON-event CLI runner over AG-UI 1.0."""

import sys
from typing import TextIO

from ag_ui.core import (
    BaseEvent,
    RunErrorEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
)

from py_agent.protocol import AgentRuntime, RunRequest
from py_agent.protocol.sources import source_text


def _render_text_event(event: BaseEvent, stdout: TextIO, stderr: TextIO) -> tuple[bool, int]:
    """Render a single AG-UI event for human-readable print mode."""
    match event:
        case TextMessageContentEvent(delta=delta):
            stdout.write(delta)
            stdout.flush()
            return True, 0
        case TextMessageEndEvent(metadata=metadata) if sources := source_text(metadata):
            stdout.write(sources)
            stdout.flush()
            return True, 0
        case RunErrorEvent(message=message):
            stderr.write(f"\nError: {message}\n")
            stderr.flush()
            return False, 1
        case _:
            return False, 0


async def _stream_events(
    runtime: AgentRuntime,
    request: RunRequest,
    *,
    json_events: bool,
    out: TextIO,
    err: TextIO,
) -> tuple[bool, int]:
    wrote_text = False
    exit_code = 0
    async for event in runtime.run_stream(request.model_copy(update={"interactive": False})):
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
    return wrote_text, exit_code


async def run_headless_stream(
    runtime: AgentRuntime,
    request: RunRequest,
    *,
    json_events: bool = False,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Stream one prompt over an already-entered AG-UI runtime."""
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    wrote_text, exit_code = await _stream_events(
        runtime,
        request,
        json_events=json_events,
        out=out,
        err=err,
    )
    if not json_events and wrote_text:
        out.write("\n")
        out.flush()
    return exit_code


async def run_headless(
    runtime: AgentRuntime,
    request: RunRequest,
    *,
    json_events: bool = False,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Enter the AG-UI runtime, execute one prompt, and write text or JSONL events."""
    async with runtime:
        return await run_headless_stream(
            runtime,
            request,
            json_events=json_events,
            stdout=stdout,
            stderr=stderr,
        )
