"""Only protocol frames reach the client, whatever else writes to standard output."""

import asyncio
import json
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager

import pytest

from py_agent.bootstrap.acp import AcpHost
from py_agent.bootstrap.cli import build_parser, build_settings_from_args
from py_agent.interfaces import acp


@contextmanager
def _process_stdio(monkeypatch: pytest.MonkeyPatch) -> Generator[tuple[int, int, int]]:
    """Stand in for the client: its ends of pipes placed on descriptors 0, 1 and 2."""
    request, reply, stray = os.pipe(), os.pipe(), os.pipe()
    saved = [os.dup(fd) for fd in (0, 1, 2)]
    for fd, end in enumerate((request[0], reply[1], stray[1])):
        os.dup2(end, fd)
        os.close(end)
    with open(0, "rb", closefd=False) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        try:
            yield request[1], reply[0], stray[0]
        finally:
            for fd, original in enumerate(saved):
                os.dup2(original, fd)
                os.close(original)
            for end in (reply[0], stray[0]):
                os.close(end)


def _ask(pipe: int, key: int, method: str, **params: object) -> None:
    frame = {"jsonrpc": "2.0", "id": key, "method": method, "params": params}
    os.write(pipe, (json.dumps(frame) + "\n").encode())


async def _frame(pipe: int) -> dict[str, object]:
    data = b""
    while not data.endswith(b"\n"):
        data += await asyncio.wait_for(asyncio.to_thread(os.read, pipe, 1), 10)
    return json.loads(data)


async def test_child_processes_and_raw_writes_cannot_break_the_frame_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = build_parser().parse_args(["--acp", "--model", "test"])
    with _process_stdio(monkeypatch) as (send, receive, stray):
        server = asyncio.create_task(
            acp.serve(AcpHost(args, build_settings_from_args), version="t")
        )
        _ask(send, 1, "initialize", protocolVersion=2, info={"name": "t3-code", "version": "t"})
        assert (await _frame(receive))["id"] == 1
        os.write(1, b"raw descriptor write\n")
        child = await asyncio.create_subprocess_exec("sh", "-c", "echo child process")
        assert await child.wait() == 0
        _ask(send, 2, "py/unknown")
        reply = await _frame(receive)
        assert reply["id"] == 2, "nothing may arrive between two frames"
        assert "error" in reply
        os.close(send)
        await asyncio.wait_for(server, 10)
        assert os.read(stray, 4096) == b"raw descriptor write\nchild process\n"
