"""Run a fork through the installed HTTP and ACP interfaces using a scripted model."""

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx2
from acp.experimental.v2 import schema as acp
from ag_ui.core import ActivitySnapshotEvent, RunFinishedEvent, ToolCallResultEvent, ToolMessage
from pydantic_ai.messages import UserPromptPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.acp.agent import AcpAgent, Sessions
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.plugins.tool_activity import CODE_GROUP, CodeGroup
from py_agent.protocol import RunRequest

_SCRIPTS = {
    "Capture": 'value = await read_file(path="receipt.txt")\n42',
    "Lookup": 'await search_conversation_history(query="codename")',
    "Results": 'await search_work_log(query="invoice")',
    "Open": "await read_work_log(seq=1)",
    "Courier": 'await search_conversation_history(query="parcelref")',
}
_HEADER = 'recall "codename" · 1 match'


async def respond(messages, info):
    _ = info
    part = next((p for p in messages[-1].parts if isinstance(p, UserPromptPart)), None)
    if part is not None and isinstance(part.content, str) and part.content in _SCRIPTS:
        args = json.dumps({"code": _SCRIPTS[part.content]})
        yield {0: DeltaToolCall(name="run_code", json_args=args)}
    else:
        yield "done"


class Host:
    provider = None

    def runtime(self, cwd, servers):
        assert cwd == Path.cwd()
        assert not servers
        return LocalRuntime(PySettings(workspace=cwd), model=FunctionModel(stream_function=respond))

    async def list_sessions(self, cwd):
        async with self.runtime(cwd, {}) as runtime:
            return await runtime.list_sessions()


async def turn(remote, thread, prompt):
    request = RunRequest(thread_id=thread, prompt=prompt)
    events = [e async for e in remote.run_stream(request)]
    assert isinstance(events[-1], RunFinishedEvent), events[-1]
    return events


def result(events):
    (event,) = [e for e in events if isinstance(e, ToolCallResultEvent)]
    return event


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


async def run():
    host = Host()
    async with host.runtime(Path.cwd(), {}) as local:
        transport = httpx2.ASGITransport(app=create_http_app(local))
        async with RemoteHttpRuntime("http://testserver", transport=transport) as remote:
            child, proof = await check_http(remote)
    await check_acp(host, child, proof)
    return {"passed": True, **proof}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run())))
