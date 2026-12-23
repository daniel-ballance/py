"""Integration tests for AG-UI 1.0 Starlette HTTP/SSE server and RemoteHttpRuntime."""

import asyncio
import socket
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from io import StringIO
from pathlib import Path

import httpx2
import pytest
import uvicorn
from ag_ui.core import (
    ActivitySnapshotEvent,
    CustomEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    ToolCallResultEvent,
    ToolMessage,
)
from ag_ui.encoder import EventEncoder
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel

from py_agent.config import PySettings
from py_agent.core.session import COMPACTED_TOOL_PLACEHOLDER, LocalRuntime
from py_agent.interfaces.cli import run_headless_stream
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.http import events as http_events
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    Composer,
    StatusBar,
    ToolCallCard,
    UserMessageCard,
)
from py_agent.protocol import (
    ACTIVITY_CODE_MODE_TOOL,
    ACTIVITY_CONTEXT_USAGE,
    EVENT_APPROVAL,
    EVENT_QUESTION,
    EVENT_STEERED,
    ApprovalReply,
    QuestionReply,
    RunRequest,
    SteerRequest,
)
from tests.pilot_helpers import wait_until, wait_until_idle


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.integration
async def test_http_server_health_info_and_validation_errors(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "ok"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "http.db")
    local = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = create_http_app(local)

    async with local:
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(base_url="http://testserver", transport=transport) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["protocol"] == "ag-ui/1.0"

            bad_json = await client.post("/agent", content=b"{invalid")
            assert bad_json.status_code == 400

            empty_msgs = await client.post(
                "/agent",
                json={
                    "threadId": "t1",
                    "runId": "r1",
                    "state": {},
                    "messages": [],
                    "tools": [],
                    "context": [],
                    "forwardedProps": {},
                },
            )
            assert empty_msgs.status_code == 400


@pytest.mark.integration
async def test_remote_http_runtime_streams_code_mode_compacts_and_renders_skills(
    tmp_path: Path,
) -> None:
    (tmp_path / "greet.txt").write_text("hello over sse\n" * 32, encoding="utf-8")
    skill_dir = tmp_path / ".py" / "skills" / "remote-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: remote-skill\ndescription: Remote skill test.\n---\n\nDo $ARGUMENTS.\n",
        encoding="utf-8",
    )

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "await read_file(path=\'greet.txt\')"}',
                )
            }
            return
        yield "Remote SSE reply."

    settings = PySettings(
        project_trusted=True, workspace=tmp_path, session_db=tmp_path / ".py" / "remote.db"
    )
    local = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    app = create_http_app(local)

    async with local:
        transport = httpx2.ASGITransport(app=app)
        remote = RemoteHttpRuntime("http://testserver", transport=transport)
        async with remote:
            assert "remote-skill" in remote.list_skills()
            rendered = await remote.render_skill_prompt("remote-skill", "work")
            assert "Do work." in rendered
            with pytest.raises(LookupError, match="Unknown skill"):
                await remote.render_skill_prompt("nonexistent")

            thread_id = await remote.new_session()
            events = [
                ev
                async for ev in remote.run_stream(
                    RunRequest(thread_id=thread_id, prompt="Read greet.txt")
                )
            ]
            assert any(isinstance(ev, RunStartedEvent) for ev in events)
            assert any(isinstance(ev, RunFinishedEvent) for ev in events)
            assert any(
                isinstance(ev, ToolCallResultEvent) and "hello over sse" in ev.content
                for ev in events
            )
            activities = [ev for ev in events if isinstance(ev, ActivitySnapshotEvent)]
            assert any(ev.activity_type == ACTIVITY_CONTEXT_USAGE for ev in activities)
            assert any(ev.activity_type == ACTIVITY_CODE_MODE_TOOL for ev in activities)
            text = "".join(ev.delta for ev in events if isinstance(ev, TextMessageContentEvent))
            assert text == "Remote SSE reply."

            sessions = await remote.list_sessions()
            assert any(item.thread_id == thread_id for item in sessions)

            compacted = await remote.compact_session(thread_id, keep_recent_messages=1)
            assert compacted.compacted is True

            snapshot = await remote.load_messages_snapshot(thread_id)
            assert any(
                isinstance(msg, ToolMessage) and msg.content == COMPACTED_TOOL_PLACEHOLDER
                for msg in snapshot.messages
            )


@pytest.mark.tui
async def test_textual_tui_drives_remote_http_runtime_end_to_end(tmp_path: Path) -> None:
    (tmp_path / "info.txt").write_text("remote tui ok\n", encoding="utf-8")

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "await read_file(path=\'info.txt\')"}',
                )
            }
            return
        yield "Streamed through HTTP SSE."

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "remote-tui.db")
    local = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    http_app = create_http_app(local)

    async with local:
        remote = RemoteHttpRuntime(
            "http://testserver",
            transport=httpx2.ASGITransport(app=http_app),
        )
        tui = PyApp(remote, settings)
        async with tui.run_test(size=(110, 34)) as pilot:
            first_thread = tui._turn_state.session_id
            composer = tui.query_one("#composer", Composer)
            composer.load_text("Read info.txt remotely")
            await pilot.press("enter")
            await wait_until_idle(tui, pilot)

            assert [c.tool_name for c in tui.query(ToolCallCard)] == ["run_code", "read_file"]
            views = list(tui.query(AssistantMessageView))
            assert len(views) == 1
            assert views[0].full_text == "Streamed through HTTP SSE."
            assert "(auto)" in str(tui.query_one("#status-bar", StatusBar).render())

            composer.load_text("/new")
            await pilot.press("enter")
            await wait_until(
                pilot,
                lambda: len(list(tui.query(UserMessageCard))) == 0,
                description="/new cleared transcript",
            )

            composer.load_text(f"/resume {first_thread}")
            await pilot.press("enter")
            await wait_until(
                pilot,
                lambda: (
                    len(list(tui.query(UserMessageCard))) >= 1
                    and len(list(tui.query(AssistantMessageView))) >= 1
                ),
                description="/resume replayed transcript",
            )


class _NotifyingServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


@asynccontextmanager
async def _tcp_runtime(local: LocalRuntime) -> AsyncGenerator[RemoteHttpRuntime]:
    http_app = create_http_app(local)
    port = _free_tcp_port()
    config = uvicorn.Config(http_app, host="127.0.0.1", port=port, log_level="error")
    server = _NotifyingServer(config)
    serve_task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(5.0):
            await server.ready.wait()
        async with RemoteHttpRuntime(f"http://127.0.0.1:{port}") as remote:
            yield remote
    finally:
        server.should_exit = True
        await serve_task


@pytest.mark.integration
async def test_http_server_and_remote_runtime_over_real_tcp(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "TCP SSE OK"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "tcp.db")
    local = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    async with _tcp_runtime(local) as remote:
        thread_id = await remote.new_session()
        events = [
            ev async for ev in remote.run_stream(RunRequest(thread_id=thread_id, prompt="ping"))
        ]
        text = "".join(ev.delta for ev in events if isinstance(ev, TextMessageContentEvent))
        assert text == "TCP SSE OK"


@pytest.mark.integration
async def test_interactive_and_headless_clients_share_server(tmp_path: Path) -> None:
    results: list[str] = []

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        tools = {tool.name for tool in info.function_tools}
        if "ask_user_question" not in tools:
            yield "headless"
        elif len(messages) == 1:
            args = (
                '{"questions":[{"header":"Format","question":"Which?",'
                '"options":[{"label":"CSV"},{"label":"PDF"}]}]}'
            )
            yield {0: DeltaToolCall(name="ask_user_question", json_args=args)}
        else:
            results.append(str(messages[-1]))
            yield "done"

    settings = PySettings(workspace=tmp_path, enabled_plugins=("ask_user",))
    local = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    async with _tcp_runtime(local) as remote, asyncio.timeout(6):
        req = RunRequest(thread_id="ui", prompt="ask", interactive=True)
        async for event in remote.run_stream(req):
            if isinstance(event, CustomEvent) and event.name == EVENT_QUESTION:
                reply = QuestionReply(id=event.value["id"], answers={"Format": "JSON"})
                with pytest.raises(LookupError):
                    await remote.catalog.answer_question("wrong", reply)
                with pytest.raises(ValueError, match="answer"):
                    await remote.catalog.answer_question(
                        "ui", QuestionReply(id=reply.id, answers={"Format": ["other"]})
                    )
                output = StringIO()
                other = req.model_copy(update={"thread_id": "batch"})
                assert await run_headless_stream(remote, other, stdout=output) == 0
                assert output.getvalue().strip() == "headless"
                await remote.catalog.answer_question("ui", reply)
        assert len(results) == 1
        assert "JSON" in results[0]
        assert "ask_user_question" not in remote.session_info("batch").tool_names


@pytest.mark.parametrize("name", [EVENT_QUESTION, EVENT_APPROVAL])
async def test_question_wait_keeps_sse_open_and_closes_on_disconnect(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    monkeypatch.setattr(http_events, "KEEPALIVE_SECONDS", 0.01)
    closed = asyncio.Event()

    async def stalled() -> AsyncIterator[CustomEvent]:
        try:
            await asyncio.Event().wait()
            yield CustomEvent(name="unreachable", value={})
        finally:
            closed.set()

    event = CustomEvent(name=name, value={"id": "pending"})
    stream = http_events.encode_events(stalled(), event, EventEncoder())
    async with asyncio.timeout(2), aclosing(stream):
        assert name in await anext(stream)
        assert (await anext(stream)).startswith(":")
    assert closed.is_set()


@pytest.mark.integration
async def test_remote_tool_approval(tmp_path: Path) -> None:
    async def stream(messages, info) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            args = """{"code":"await write_file(path='note', content='yes')"}"""
            yield {0: DeltaToolCall(name="run_code", json_args=args)}
        else:
            yield "done"

    settings = PySettings(
        workspace=tmp_path,
        enabled_plugins=("permissions",),
        plugins={"permissions": {"protected_paths": ["note"]}},
    )
    local = LocalRuntime(settings, model=FunctionModel(stream_function=stream))
    async with _tcp_runtime(local) as remote, asyncio.timeout(6):
        view = await remote.catalog.session_panel("permissions", "ui")
        assert "Protected paths · note" in view.notice
        req = RunRequest(thread_id="ui", prompt="write", interactive=True)
        async for event in remote.run_stream(req):
            if isinstance(event, CustomEvent) and event.name == EVENT_APPROVAL:
                assert not (tmp_path / "note").exists()
                key = event.value["id"]
                with pytest.raises(ValueError, match="once"):
                    await remote.catalog.answer_approval(
                        "ui", ApprovalReply(id=key, decision="remember")
                    )
                await remote.catalog.answer_approval("ui", ApprovalReply(id=key, decision="allow"))
    assert (tmp_path / "note").read_text() == "yes"


@pytest.mark.integration
async def test_remote_steering_receipts_and_validation(tmp_path: Path) -> None:
    ready, resume = asyncio.Event(), asyncio.Event()

    async def generate(messages, info) -> AsyncIterator[str]:
        if len(messages) == 1:
            ready.set()
            await resume.wait()
            yield "initial"
        else:
            yield messages[-1].parts[-1].content

    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    local = LocalRuntime(settings, model=FunctionModel(stream_function=generate))
    async with _tcp_runtime(local) as remote:

        async def collect():
            return [
                ev
                async for ev in remote.run_stream(
                    RunRequest(thread_id="thread", run_id="r", prompt="wait")
                )
            ]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(ready.wait(), 5)
        item = SteerRequest(id="s1", run_id="r", prompt="changed")
        assert await remote.steer("thread", item)
        resume.set()
        events = await task
        assert [
            ev.value["id"]
            for ev in events
            if isinstance(ev, CustomEvent) and ev.name == EVENT_STEERED
        ] == ["s1"]
        assert (
            "".join(ev.delta for ev in events if isinstance(ev, TextMessageContentEvent))
            == "initialchanged"
        )
        assert not await remote.steer("thread", item)
        invalid = item.model_copy(update={"prompt": ""})
        with pytest.raises(RuntimeError, match="Could not steer"):
            await remote.steer("thread", invalid)


async def test_rename_rejects_a_body_without_a_label(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, enabled_plugins=())
    async with LocalRuntime(settings, model=TestModel()) as local:
        transport = httpx2.ASGITransport(app=create_http_app(local))
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.patch("/sessions/t", json={"name": "wrong field"})
    assert resp.status_code == httpx2.codes.BAD_REQUEST
    assert "label" in resp.json()["error"]
