"""Integration tests for AG-UI 1.0 Starlette HTTP/SSE server and RemoteHttpRuntime."""

import asyncio
import socket
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
import uvicorn
from ag_ui.core import (
    ActivitySnapshotEvent,
    RunFinishedEvent,
    RunStartedEvent,
    TextMessageContentEvent,
    ToolCallResultEvent,
    ToolMessage,
)
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import COMPACTED_TOOL_PLACEHOLDER, LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.widgets import (
    AssistantMessageView,
    Composer,
    StatusBar,
    ToolCallCard,
    UserMessageCard,
)
from py_agent.protocol import ACTIVITY_CODE_MODE_TOOL, ACTIVITY_CONTEXT_USAGE, RunRequest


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
    (tmp_path / "greet.txt").write_text("hello over sse\n", encoding="utf-8")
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

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "remote.db")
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
            await pilot.pause()
            if tui._active_task is not None:
                await tui._active_task
            await pilot.pause()

            assert len(list(tui.query(ToolCallCard))) == 1
            views = list(tui.query(AssistantMessageView))
            assert len(views) == 1
            assert views[0].full_text == "Streamed through HTTP SSE."
            assert "(auto)" in str(tui.query_one("#status-bar", StatusBar).render())

            composer.load_text("/new")
            await pilot.press("enter")
            await pilot.pause()
            assert len(list(tui.query(UserMessageCard))) == 0

            composer.load_text(f"/resume {first_thread}")
            await pilot.press("enter")
            await pilot.pause()
            assert len(list(tui.query(UserMessageCard))) >= 1
            assert len(list(tui.query(AssistantMessageView))) >= 1


class _NotifyingServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


@pytest.mark.integration
async def test_http_server_and_remote_runtime_over_real_tcp(tmp_path: Path) -> None:
    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "TCP SSE OK"

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "tcp.db")
    local = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    http_app = create_http_app(local)
    port = _free_tcp_port()
    config = uvicorn.Config(http_app, host="127.0.0.1", port=port, log_level="error")
    server = _NotifyingServer(config)
    serve_task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(5.0):
            await server.ready.wait()
        async with RemoteHttpRuntime(f"http://127.0.0.1:{port}") as remote:
            thread_id = await remote.new_session()
            events = [
                ev async for ev in remote.run_stream(RunRequest(thread_id=thread_id, prompt="ping"))
            ]
            text = "".join(ev.delta for ev in events if isinstance(ev, TextMessageContentEvent))
            assert text == "TCP SSE OK"
    finally:
        server.should_exit = True
        await serve_task
