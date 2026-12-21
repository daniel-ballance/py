"""Drive the installed wheel over real loopback TCP and verify durable history after restart."""

import asyncio
import json
import socket
from collections.abc import AsyncIterator
from pathlib import Path

import uvicorn
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import Composer, ToolCallCard


class Server(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


def workspace(name: str) -> PySettings:
    root = Path.cwd() / name
    root.mkdir()
    (root / "shared.txt").write_text(f"file-from-{name}")
    return PySettings(workspace=root, enabled_plugins=(), session_db=root / "sessions.db")


def verify_history(text: str) -> None:
    for marker in ("file-from-server", "file-from-client", "TUI client"):
        if marker not in text:
            msg = f"Missing workspace evidence for {marker}"
            raise ValueError(msg)
    if "excluded-output" in text or "client-only-content" in text:
        msg = "Unexpected client data in the model history"
        raise ValueError(msg)


async def submit(url: str, client: PySettings) -> None:
    app = PyApp(RemoteHttpRuntime(url), client, thread_id="connected")
    async with app.run_test() as pilot:
        composer = app.query_one(Composer)
        for count, command in enumerate(("!!printf excluded-output", "!cat shared.txt"), 1):
            composer.load_text(command)
            await pilot.press("enter")
            while len(cards := app.query(ToolCallCard)) < count or not cards.last().title.endswith(
                "(done)"
            ):
                await pilot.pause(0.02)
        composer.load_text("Read @shared.txt and @private.txt")
        await pilot.press("enter")
        while composer.has_class("running") or not await app.runtime.list_sessions():
            await pilot.pause(0.02)


async def run() -> None:
    client, server = workspace("client"), workspace("server")
    (client.workspace / "private.txt").write_text("client-only-content")
    prompts: list[str] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = info
        prompts.append(str(messages[-1]))
        yield "verified-remote-response"

    runtime = LocalRuntime(server, model=FunctionModel(stream_function=stream))
    config = uvicorn.Config(create_http_app(runtime), host="127.0.0.1", port=0, log_level="error")
    service = Server(config)
    with config.bind_socket() as listener:
        task = asyncio.create_task(service.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(20):
                await service.ready.wait()
                await submit(f"http://127.0.0.1:{listener.getsockname()[1]}", client)
        finally:
            service.should_exit = True
            await asyncio.wait_for(task, timeout=5)
    (prompt,) = prompts
    verify_history(prompt)
    async with LocalRuntime(server, model=FunctionModel(stream_function=stream)) as restarted:
        snapshot = str(await restarted.load_messages_snapshot("connected"))
        verify_history(snapshot)
        if "verified-remote-response" not in snapshot or client.resolved_session_db.exists():
            msg = "Turn did not persist exclusively on the server"
            raise ValueError(msg)
    print(json.dumps({"passed": True, "transport": "tcp", "restart": True, "client_shell": True}))


if __name__ == "__main__":
    asyncio.run(run())
