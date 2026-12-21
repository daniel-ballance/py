"""Headless print and JSON-event CLI runner over AG-UI 1.0."""

import sys
from typing import TextIO

from ag_ui.core import RunErrorEvent

from py_agent.interfaces.cli.answers import PlainAnswerRenderer
from py_agent.protocol import AgentRuntime, ConcurrentRunError, RunRequest


async def _stream_events(
    runtime: AgentRuntime,
    request: RunRequest,
    *,
    json_events: bool,
    out: TextIO,
    err: TextIO,
) -> tuple[bool, int]:
    if json_events:
        exit_code = 0
        async for event in runtime.run_stream(request.model_copy(update={"interactive": False})):
            out.write(event.model_dump_json(by_alias=True) + "\n")
            out.flush()
            if isinstance(event, RunErrorEvent):
                exit_code = 1
        return False, exit_code
    renderer = PlainAnswerRenderer(out, err)
    async for event in runtime.run_stream(request.model_copy(update={"interactive": False})):
        renderer.handle(event)
    return renderer.wrote_text, renderer.exit_code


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
    try:
        wrote_text, exit_code = await _stream_events(
            runtime,
            request,
            json_events=json_events,
            out=out,
            err=err,
        )
    except ConcurrentRunError as exc:
        err.write(f"Error: {exc}\n")
        err.flush()
        return 1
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
