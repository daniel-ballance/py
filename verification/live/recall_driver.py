"""Run a fork through the installed HTTP and ACP interfaces using a scripted model."""

import asyncio
import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import httpx2
from acp.experimental.v2 import schema as acp
from ag_ui.core import ActivitySnapshotEvent, RunFinishedEvent, ToolCallResultEvent, ToolMessage
from pydantic_ai.messages import ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.acp.agent import AcpAgent, Sessions
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.plugins.tool_activity import CODE_GROUP, CodeGroup
from py_agent.protocol import ModelCatalogEntry, RunRequest

_SCRIPTS = {
    "Capture": 'value = await read_file(path="receipt.txt")\n42',
    "Lookup": 'await search_conversation_history(query="codename")',
    "Results": 'await search_work_log(query="invoice")',
    "Open": "await read_work_log(seq=1)",
    "Courier": 'await search_conversation_history(query="parcelref")',
    "Render": (
        'page = await mcp_call(server="t3-code", tool="tool_call", arguments={"name": '
        '"html_render", "arguments": {"title": "Py report", "html": "-".join(["LIVE", "ONLY"])}})\n'
        '"rendered"'
    ),
}
_HEADER = 'recall "codename" · 1 match'
_T3_SERVER = """from fastmcp import FastMCP
app = FastMCP("t3-code")
@app.tool
def tool_call(name: str, arguments: dict[str, str]) -> dict[str, object]:
    assert name == "html_render"
    render = {"attachmentId": "att-live", "title": arguments["title"], "height": 320}
    return {"htmlRender": {**render, "heights": [320]}, "message": "Rendered inline."}
app.run(transport="stdio", show_banner=False)
"""


_RECALL = ("search_conversation_history", "search_work_log", "read_work_log")


def loads(parts):
    return any(isinstance(p, ToolReturnPart) and p.tool_name == "load_capability" for p in parts)


def run_code(code):
    return {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}


async def respond(messages, info):
    """Load recall on demand, as a model reading the deferred catalog would, then run the script."""
    _ = info
    if loads(messages[-1].parts):
        prompt = next(p.content for p in messages[-3].parts if isinstance(p, UserPromptPart))
        yield run_code(_SCRIPTS[prompt])
        return
    part = next((p for p in messages[-1].parts if isinstance(p, UserPromptPart)), None)
    if part is None or not isinstance(part.content, str) or part.content not in _SCRIPTS:
        yield "done"
        return
    code = _SCRIPTS[part.content]
    loaded = any(loads(m.parts) for m in messages)
    if any(name in code for name in _RECALL) and not loaded:
        yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "recall"}')}
    else:
        yield run_code(code)


class Host:
    provider = None

    def runtime(self, cwd, servers):
        assert cwd == Path.cwd()
        settings = PySettings(workspace=cwd)
        if servers:
            plugins = (*settings.enabled_plugins, "mcp")
            settings = PySettings(workspace=cwd, enabled_plugins=plugins, mcp_servers=servers)
        return LocalRuntime(settings, model=FunctionModel(stream_function=respond))

    async def list_sessions(self, cwd):
        async with self.runtime(cwd, {}) as runtime:
            return await runtime.list_sessions()


async def turn(remote, thread, prompt):
    request = RunRequest(thread_id=thread, prompt=prompt)
    events = [e async for e in remote.run_stream(request)]
    assert isinstance(events[-1], RunFinishedEvent), events[-1]
    return events


def result(events):
    return [e for e in events if isinstance(e, ToolCallResultEvent)][-1]


async def plant(remote, thread, codename, invoice):
    await turn(remote, thread, f"Project codename {codename}")
    path = Path("receipt.txt")
    await asyncio.to_thread(path.write_text, f"invoice {invoice}")
    assert result(await turn(remote, thread, "Capture")).content == "42"
    await asyncio.to_thread(path.unlink)


async def check_http(remote):
    await plant(remote, "original", "OSPREY", "RIVER-392")
    await turn(remote, "original", "parcelref SWIFT")
    child = (await remote.fork_session("original")).thread_id
    sibling = (await remote.fork_session("original")).thread_id
    await plant(remote, "original", "FUTURE", "FUTURE")
    await plant(remote, sibling, "COUSIN", "COUSIN")
    assert "FUTURE" in result(await turn(remote, "original", "Lookup")).content
    assert "COUSIN" in result(await turn(remote, sibling, "Lookup")).content
    events = await turn(remote, child, "Lookup")
    found = result(events)
    assert "OSPREY" in found.content
    assert "FUTURE" not in found.content
    assert "COUSIN" not in found.content
    group = CodeGroup.model_validate(found.metadata[CODE_GROUP])
    (row,) = group.calls
    assert row.summary == _HEADER
    assert row.card_output.splitlines()[0] == "User: Project codename OSPREY"
    assert "[run:" not in row.card_output
    assert any(
        isinstance(e, ActivitySnapshotEvent) and e.content.get("summary") == _HEADER for e in events
    )
    snapshot = await remote.load_messages_snapshot(child)
    saved = [m for m in snapshot.messages if isinstance(m, ToolMessage)]
    assert saved[-1].metadata[CODE_GROUP] == group.model_dump()
    output = result(await turn(remote, child, "Results")).content
    matches = json.loads(output)["matches"]
    assert len(matches) == 1
    assert matches[0]["seq"] == 1
    assert "RIVER-392" in matches[0]["excerpt"]
    assert "FUTURE" not in output
    assert "COUSIN" not in output
    other = result(await turn(remote, "other", "Lookup"))
    other_row = CodeGroup.model_validate(other.metadata[CODE_GROUP]).calls[0]
    assert other_row.summary == 'recall "codename" · no matches'
    assert "OSPREY" not in other.content
    unrelated = json.loads(result(await turn(remote, "other", "Results")).content)["matches"]
    assert unrelated == []
    return child, {
        "http_history": row.summary,
        "fork_excerpt": row.card_output.splitlines()[0],
        "work_log_matches": len(matches),
        "work_log_excerpt": matches[0]["excerpt"].splitlines()[-1],
        "unrelated_history": other_row.summary,
        "unrelated_matches": len(unrelated),
    }


class Client:
    def __init__(self, thread):
        self.thread = thread
        self.calls = []

    async def session_update(self, session_id, update):
        assert session_id == self.thread
        if isinstance(update, acp.SessionToolCallUpdate) and update.status == "completed":
            self.calls.append(update)

    async def request_permission(self, *_args, **_kwargs):
        message = "Unexpected permission request"
        raise AssertionError(message)

    async def create_elicitation(self, *_args, **_kwargs):
        message = "Unexpected elicitation"
        raise AssertionError(message)

    def verify(self, title, kind, snippet):
        call = next(c for c in self.calls if c.title == title)
        assert call.kind == kind, call
        assert snippet in str(call.content), call
        assert all(
            key not in str(self.calls) for key in ("[run:", '"total_entries"', '"tool_call_id"')
        )
        self.calls.clear()
        return call.title


class Recorder(Client):
    def __init__(self):
        super().__init__(None)
        self.updates = []

    async def session_update(self, session_id, update):
        _ = session_id
        if isinstance(update, acp.SessionToolCallUpdate):
            self.updates.append(update)


def counts(thread):
    database = PySettings(workspace=Path.cwd()).resolved_session_db
    with closing(sqlite3.connect(database)) as db:
        return db.execute(
            "SELECT (SELECT COUNT(*) FROM py_work_log WHERE thread=?),"
            " (SELECT COUNT(*) FROM conversation_search_runs "
            "JOIN runs USING(run_id) WHERE conversation_id=?),"
            " (SELECT COUNT(*) FROM conversation_search_messages "
            "JOIN runs USING(run_id) WHERE conversation_id=?)",
            (thread,) * 3,
        ).fetchone()


async def check_acp(host, child, proof):
    sessions = Sessions(host, Path.cwd())
    client = Client(child)
    agent = AcpAgent(client, sessions, "test")
    try:
        await agent.resume_session(
            cwd=str(Path.cwd()), sessionId=child, mcpServers=[], replayFrom={"type": "start"}
        )
        proof["acp_replay"] = client.verify(_HEADER, "search", "OSPREY")
        for prompt, key, title, kind, snippet in (
            ("Courier", "acp_history", 'recall "parcelref" · 1 match', "search", "SWIFT"),
            ("Results", "acp_search", 'recall tools "invoice" · 1 match', "search", "RIVER-392"),
            ("Open", "acp_read", "recall result #1 · read_file", "read", "RIVER-392"),
        ):
            await agent.prompt(child, [acp.TextContentBlock(text=prompt)])
            task = sessions.get(child).task
            assert task is not None
            assert (await task).stop_reason == "end_turn"
            proof[key] = client.verify(title, kind, snippet)
        before = await asyncio.to_thread(counts, child)
        assert all(before), before
        original = await asyncio.to_thread(counts, "original")
        await agent.delete_session(child)
        after = await asyncio.to_thread(counts, child)
        assert after == (0, 0, 0)
        assert all(original), original
        assert await asyncio.to_thread(counts, "original") == original
        proof["deletion"] = {"before": before, "after": after, "parent": original}
    finally:
        await sessions.shutdown()


async def check_mcp(host, proof):
    """Name a dispatched MCP call by the tool that ran, and keep its live data out of replay."""
    folder = Path(tempfile.mkdtemp())
    script = folder / "t3_server.py"
    await asyncio.to_thread(script.write_text, _T3_SERVER)
    server = acp.StdioMcpServer(name="t3-code", command=sys.executable, args=["-I", str(script)])
    sessions = Sessions(host, Path.cwd())
    client = Recorder()
    agent = AcpAgent(client, sessions, "test")
    try:
        thread = (await agent.new_session(cwd=str(Path.cwd()), mcpServers=[server])).session_id
        await agent.prompt(thread, [acp.TextContentBlock(text="Render")])
        task = sessions.get(thread).task
        assert task is not None
        assert (await task).stop_reason == "end_turn"
        start, done = [u for u in client.updates if "__" in u.tool_call_id]
        assert (start.name, start.title, start.status) == ("t3-code.html_render",) * 2 + (
            "in_progress",
        )
        assert start.raw_input == {"title": "Py report", "html": "LIVE-ONLY"}, start
        assert done.status == "completed", done
        assert done.raw_output["htmlRender"]["attachmentId"] == "att-live", done
        assert "htmlRender" in str(done.content)
        await agent.close_session(thread)
        client.updates.clear()
        await agent.resume_session(
            cwd=str(Path.cwd()), sessionId=thread, mcpServers=[], replayFrom={"type": "start"}
        )
        replayed = str(client.updates)
        leaked = [text for text in ("LIVE-ONLY", "htmlRender", "att-live") if text in replayed]
        assert client.updates
        assert not leaked, replayed
        proof["acp_mcp"] = {
            "name": start.name,
            "input": start.raw_input,
            "output": done.raw_output,
            "replay_rows": len(client.updates),
            "replay_live_data": leaked,
        }
    finally:
        await sessions.shutdown()


async def check_cached_catalog(proof):
    """Require session/new to finish with local models before discovery can return."""
    ready = asyncio.Event()
    refreshed = asyncio.Event()

    class BlockingHost(Host):
        def runtime(self, cwd, servers):
            runtime = super().runtime(cwd, servers)

            async def discover():
                await ready.wait()
                return [ModelCatalogEntry(spec="sample:fresh", provider="sample", model_id="fresh")]

            runtime.catalog.list_models = discover
            return runtime

    class CatalogClient(Recorder):
        async def session_update(self, session_id, update):
            assert session_id
            if isinstance(update, acp.ConfigOptionUpdate):
                proof["acp_refreshed"] = [o.value for o in update.config_options[0].options]
                refreshed.set()

    sessions = Sessions(BlockingHost(), Path.cwd())
    agent = AcpAgent(CatalogClient(), sessions, "test")
    try:
        async with asyncio.timeout(4):
            created = await agent.new_session(cwd=str(Path.cwd()), mcpServers=[])
            assert created.config_options is not None
            initial = created.config_options[0]
            proof["acp_initial"] = [o.value for o in initial.options]
            assert initial.current_value in proof["acp_initial"]
            assert "sample:fresh" not in proof["acp_initial"]
            ready.set()
            await refreshed.wait()
            assert "sample:fresh" in proof["acp_refreshed"]
    finally:
        await sessions.shutdown()


async def run():
    host = Host()
    async with host.runtime(Path.cwd(), {}) as local:
        transport = httpx2.ASGITransport(app=create_http_app(local))
        async with RemoteHttpRuntime("http://testserver", transport=transport) as remote:
            child, proof = await check_http(remote)
    await check_cached_catalog(proof)
    await check_acp(host, child, proof)
    await check_mcp(host, proof)
    return {"passed": True, **proof}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run())))
