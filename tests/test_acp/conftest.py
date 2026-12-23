"""Exercise the installed entry point using the frames sent by T3's ACP client."""

import asyncio
import json
import socket
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest

from py_agent.bootstrap.acp import AcpHost
from py_agent.bootstrap.cli import build_parser, build_settings_from_args
from py_agent.interfaces.acp import serve_connection

_PLUGIN = """
import asyncio
import json
import os
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from py_agent.plugins import PyPlugin, ProviderExtension
from py_agent.protocol import ModelCatalogEntry

print("A plugin wrote to stdout")
os.write(1, b"A plugin wrote to descriptor 1\\n")

async def models(force):
    return [ModelCatalogEntry(spec='sample:'+key, provider='sample', model_id=key,
            reasoning_levels=['low', 'high'],fast_supported=True) for key in ('a', 'b')]

def resolve(name, profile):
    async def respond(messages,info):
        text = str(messages[-1])
        if 'wait here' in text:
            await asyncio.sleep(60)
        if 'ask me' in text:
            q={'header':'Color','question':'Which color?',
               'options':[{'label':'Red'},{'label':'Blue'}]}
            data=json.dumps({'questions':[q]})
            yield {0:DeltaToolCall(name='ask_user_question',json_args=data)}
        elif 'write something' in text:
            code="await write_file(path='out.txt', content='sample')"
            yield {0:DeltaToolCall(name='run_code',json_args=json.dumps({'code':code}))}
        elif 'make a plan' in text:
            code="await write_plan(items=[{'content':'Build','status':'in_progress'}])"
            yield {0:DeltaToolCall(name='run_code',json_args=json.dumps({'code':code}))}
        elif 'fail now' in text:
            raise ValueError('deliberate failure')
        else:
            yield name + ' '
            yield 'answer'
    def summarize(messages, info):
        return ModelResponse(parts=[TextPart('compact summary')])
    return FunctionModel(summarize, stream_function=respond, profile=profile)

class Provider(PyPlugin):
    name='sample'
    def provider(self,ctx):
        return ProviderExtension(prefix='sample',resolve=resolve,models=models)
"""


class Wire:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        self.updates = []
        self.seq = 0
        self.cancelled = []

    async def send(self, method, **params):
        self.seq += 1
        frame = {"method": method, "params": params}
        if method != "session/cancel":
            frame["id"] = self.seq
        await self.write(frame)
        return self.seq

    async def write(self, frame):
        line = json.dumps({"jsonrpc": "2.0", **frame}) + "\n"
        self.writer.write(line.encode())
        await self.writer.drain()

    async def read(self):
        line = await asyncio.wait_for(self.reader.readline(), 10)
        assert line, "ACP agent closed the connection"
        frame = json.loads(line)
        if frame.get("method") == "$/cancel_request":
            self.cancelled.append(frame["params"]["requestId"])
            return await self.read()
        if frame.get("method") == "session/update":
            self.updates.append(frame["params"]["update"])
        return frame

    async def response(self, key):
        while (frame := await self.read()).get("id") != key:
            assert frame["method"] == "session/update", frame
        return frame

    async def rpc(self, method, **params):
        result = await self.response(await self.send(method, **params))
        assert "error" not in result, result
        return result["result"]

    async def until(self, method):
        while (frame := await self.read()).get("method") != method:
            assert frame.get("method") == "session/update", frame
        return frame

    async def idle(self):
        while not self.updates or self.updates[-1].get("state") != "idle":
            await self.until("session/update")
        result = self.updates[-1]
        assert result["sessionUpdate"] == "state_update"
        return result

    async def prompt(self, thread, text):
        self.updates.clear()
        return await self.rpc(
            "session/prompt", sessionId=thread, prompt=[{"type": "text", "text": text}]
        )


@asynccontextmanager
async def _local(tmp_path, model) -> AsyncGenerator[Wire]:
    args = build_parser().parse_args(["--acp", "--model", model])
    host = AcpHost(args, build_settings_from_args)
    left, right = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=left)
    incoming, outgoing = await asyncio.open_connection(sock=right)
    task = asyncio.create_task(serve_connection(host, incoming, outgoing, version="test"))
    try:
        yield Wire(reader, writer)
    finally:
        writer.close()
        await writer.wait_closed()
        await asyncio.wait_for(task, 5)


@asynccontextmanager
async def _external(tmp_path, model) -> AsyncGenerator[Wire]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "py_agent.bootstrap.cli",
        "acp",
        "--model",
        model,
        cwd=tmp_path,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        yield Wire(proc.stdout, proc.stdin)
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        try:
            assert await asyncio.wait_for(proc.wait(), 5) == 0
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


@pytest.fixture
def agent():
    return _agent


@asynccontextmanager
async def _agent(
    tmp_path, version=2, *, external=False, model="sample:a", trust="ask"
) -> AsyncGenerator[Wire]:
    home = tmp_path / "py-home"
    plugins = home / "plugins"
    plugins.mkdir(parents=True, exist_ok=True)
    (plugins / "sample.py").write_text(_PLUGIN)
    (home / "config.toml").write_text(
        f'default_project_trust="{trust}"\n'
        'enabled_plugins=["plan","permissions","ask_user","skills"]\n'
        '[plugins.permissions]\nmode="read-only"\n'
    )
    connection = _external if external else _local
    async with connection(tmp_path, model) as wire:
        info = {"name": "t3-code", "version": "test"}
        capabilities = {"elicitation": {"form": {}}}
        result = await wire.rpc(
            "initialize",
            protocolVersion=version,
            info=info,
            clientInfo=info,
            capabilities=capabilities,
            clientCapabilities=capabilities,
        )
        assert result["protocolVersion"] == version
        assert result["info" if version == 2 else "agentInfo"]["name"] == "py"
        yield wire
