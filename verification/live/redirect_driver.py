"""Isolated built-wheel verification-redirect loopback driver for headless CLI."""

import asyncio
import json
import socket
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import uvicorn
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai_harness.require_verification import (
    DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS,
    RequireVerification,
)

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import create_http_app
from py_agent.plugins import PluginContext, PluginRegistry, PyPlugin


class ReadyServer(uvicorn.Server):
    """Uvicorn server signaling when its bound socket is ready to accept requests."""

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


class _VerificationPlugin(PyPlugin):
    name = "verify-redirect"
    description = "Require verification after code edits."

    def agent_capability(self, ctx: PluginContext) -> AbstractCapability[None]:
        _ = ctx
        return RequireVerification(max_attempts=1)


async def _stream_redirect(
    messages: list[ModelMessage],
    info: AgentInfo,
) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
    _ = info
    request_count = sum(1 for msg in messages if msg.kind == "request")
    if request_count == 1:
        args = json.dumps({"code": "await write_file(path='calc.py', content='VALUE = 1\\n')"})
        yield {0: DeltaToolCall(name="run_code", json_args=args)}
        return
    yield f"candidate {request_count}"


async def _run_cli(
    py_bin: Path,
    url: str,
    client_ws: Path,
    *,
    json_mode: bool,
) -> tuple[int, str, str]:
    cmd = [str(py_bin), "-p", "Write calc.py", "--connect", url, "-w", str(client_ws)]
    if json_mode:
        cmd.insert(3, "--json")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(client_ws),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=30)
    code = proc.returncode if proc.returncode is not None else -1
    return code, raw_out.decode("utf-8"), raw_err.decode("utf-8")


def _verify_json_events(stdout: str, stderr: str, code: int) -> dict[str, object]:
    if code != 0 or stderr:
        msg = f"Unexpected JSON CLI result: code={code}, stderr={stderr!r}"
        raise AssertionError(msg)
    if DEFAULT_REQUIRE_VERIFICATION_INSTRUCTIONS in stdout:
        msg = "Internal RequireVerification instructions leaked into --json stdout"
        raise AssertionError(msg)
    events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    types = [str(ev.get("type", "")) for ev in events]
    if "RUN_STARTED" not in types or "RUN_FINISHED" not in types:
        msg = f"Missing lifecycle events in redirect --json output: {types}"
        raise AssertionError(msg)
    deltas = "".join(
        str(ev.get("delta", "")) for ev in events if ev.get("type") == "TEXT_MESSAGE_CONTENT"
    )
    if "candidate 2" not in deltas or "candidate 3" not in deltas:
        msg = f"Expected both candidate 2 and candidate 3 in --json output, got {deltas!r}"
        raise AssertionError(msg)
    has_provisional = any(
        ev.get("type") == "TEXT_MESSAGE_START"
        and isinstance(ev.get("metadata"), dict)
        and ev["metadata"].get("py.provisional") is True
        for ev in events
    )
    has_superseded = any(
        ev.get("type") == "CUSTOM"
        and ev.get("name") == "py.answer"
        and isinstance(ev.get("value"), dict)
        and ev["value"].get("status") == "superseded"
        for ev in events
    )
    if not has_provisional or not has_superseded:
        msg = (
            f"Missing provisional/superseded markers: "
            f"provisional={has_provisional}, superseded={has_superseded}"
        )
        raise AssertionError(msg)
    return {
        "event_count": len(events),
        "has_provisional": has_provisional,
        "has_superseded": has_superseded,
    }


async def run(py_bin: Path, root: Path) -> None:
    server_ws = root / "server-ws"
    client_ws = root / "client-ws"
    server_ws.mkdir(parents=True, exist_ok=True)
    client_ws.mkdir(parents=True, exist_ok=True)
    registry = PluginRegistry()
    registry.register(_VerificationPlugin())
    settings = PySettings(
        workspace=server_ws,
        enabled_plugins=(),
        session_db=root / "redirect.db",
    )
    runtime = LocalRuntime(
        settings,
        model=FunctionModel(stream_function=_stream_redirect),
        plugins=registry,
    )
    config = uvicorn.Config(create_http_app(runtime), host="127.0.0.1", port=0, log_level="error")
    server = ReadyServer(config)
    with config.bind_socket() as listener:
        port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(45):
                await server.ready.wait()
                plain_code, plain_out, plain_err = await _run_cli(
                    py_bin, url, client_ws, json_mode=False
                )
                if plain_code != 0 or plain_out != "candidate 3\n" or plain_err != "":
                    msg = (
                        f"Unexpected plain redirect CLI result: code={plain_code}, "
                        f"stdout={plain_out!r}, stderr={plain_err!r}"
                    )
                    raise AssertionError(msg)
                json_code, json_out, json_err = await _run_cli(
                    py_bin, url, client_ws, json_mode=True
                )
                json_proof = _verify_json_events(json_out, json_err, json_code)
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=5)
    print(
        json.dumps(
            {
                "passed": True,
                "plain_stdout": plain_out,
                "plain_exit_code": plain_code,
                **json_proof,
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]), Path(sys.argv[2])))
