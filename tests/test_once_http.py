"""HTTP/SSE transport tests for one-prompt turn overrides and 400 validation errors."""

import asyncio
import socket
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx2
import pytest
import uvicorn
from ag_ui.core import ActivitySnapshotEvent, BaseEvent, EventType
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.plugins import PluginContext, PluginRegistry, ProviderExtension, PyPlugin
from py_agent.protocol import (
    ACTIVITY_CONTEXT_USAGE,
    ConcurrentRunError,
    ModelCatalogEntry,
    RunRequest,
)


@dataclass(slots=True)
class _CallRecord:
    model_id: str
    thinking: object


class _HttpProbePlugin(PyPlugin):
    name = "probe"

    def __init__(self, calls: list[_CallRecord], *, gate: asyncio.Event | None = None) -> None:
        self.calls = calls
        self._gate = gate
        self.started = asyncio.Event()

    def provider(self, ctx: PluginContext) -> ProviderExtension:
        _ = ctx

        def resolve(model_id: str, _profile: str | None) -> Model:
            step = 0

            async def _stream(
                messages: list[ModelMessage], info: AgentInfo
            ) -> AsyncIterator[str | DeltaToolCalls]:
                nonlocal step
                self.calls.append(
                    _CallRecord(model_id=model_id, thinking=info.model_request_parameters.thinking)
                )
                if model_id == "slow":
                    self.started.set()
                    if self._gate is not None:
                        await self._gate.wait()
                step += 1
                if model_id == "review" and step == 1 and len(messages) == 1:
                    yield {0: DeltaToolCall(name="run_code", json_args='{"code": "\'x\' * 400"}')}
                    return
                yield f"http:{model_id}:{step}"

            def _req(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
                return ModelResponse(parts=[TextPart(f"summary:{model_id}")])

            return FunctionModel(
                _req, stream_function=_stream, profile=ModelProfile(supports_thinking=True)
            )

        async def models(_refresh) -> list[ModelCatalogEntry]:
            return [
                ModelCatalogEntry(
                    spec="probe:daily",
                    model_id="daily",
                    provider="probe",
                    reasoning_levels=["low", "medium"],
                    context_window=64000,
                ),
                ModelCatalogEntry(
                    spec="probe:review",
                    model_id="review",
                    provider="probe",
                    reasoning_levels=["low", "high"],
                    context_window=128000,
                    max_context_window=256000,
                ),
                ModelCatalogEntry(
                    spec="probe:slow",
                    model_id="slow",
                    provider="probe",
                    reasoning_levels=["low"],
                    context_window=64000,
                ),
            ]

        return ProviderExtension(prefix="probe", resolve=resolve, models=models)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ReadyServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        self.ready.set()


@asynccontextmanager
async def _remote_server(local: LocalRuntime) -> AsyncGenerator[RemoteHttpRuntime]:
    app = create_http_app(local)
    port = _free_port()
    server = _ReadyServer(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(5.0):
            await server.ready.wait()
        async with RemoteHttpRuntime(f"http://127.0.0.1:{port}") as remote:
            yield remote
    finally:
        server.should_exit = True
        await task


def _settings(tmp_path: Path) -> PySettings:
    return PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "http.db",
        model="probe:daily",
        reasoning_effort="medium",
    )


@pytest.mark.integration
async def test_http_400_before_sse_for_invalid_payloads_and_turn_controls(tmp_path: Path) -> None:
    calls: list[_CallRecord] = []
    local = LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([_HttpProbePlugin(calls)]))
    app = create_http_app(local)
    async with local:
        await local.catalog.list_models()
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(base_url="http://testserver", transport=transport) as client:
            bad_payloads = [
                {"thread_id": "t1", "prompt": "hi", "reasoning_effort": 0},
                {"thread_id": "t1", "prompt": "hi", "context_window": 0},
                {"thread_id": "t1", "prompt": "hi", "model_override": "   "},
                {
                    "threadId": "t1",
                    "runId": "r1",
                    "state": {},
                    "messages": [{"id": "u1", "role": "user", "content": "hi"}],
                    "tools": [],
                    "context": [],
                    "forwardedProps": {"reasoningEffort": True},
                },
                {
                    "threadId": "t1",
                    "runId": "r2",
                    "state": {},
                    "messages": [{"id": "u1", "role": "user", "content": "hi"}],
                    "tools": [],
                    "context": [],
                    "forwardedProps": {"reasoningEffort": "xhigh"},
                },
                {
                    "threadId": "t1",
                    "runId": "r3",
                    "state": {},
                    "messages": [{"id": "u1", "role": "user", "content": "hi"}],
                    "tools": [],
                    "context": [],
                    "forwardedProps": {"contextWindow": 999999},
                },
            ]
            for payload in bad_payloads:
                resp = await client.post("/agent", json=payload)
                assert resp.status_code == 400
                assert resp.headers["content-type"].startswith("application/json")
                assert "error" in resp.json()
            assert not calls


@pytest.mark.integration
async def test_remote_multistep_override_revert_rejection_retry_and_compaction(
    tmp_path: Path,
) -> None:
    calls: list[_CallRecord] = []
    gate = asyncio.Event()
    plugin = _HttpProbePlugin(calls, gate=gate)
    local = LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin]))
    async with _remote_server(local) as remote:
        await remote.catalog.list_models()

        with pytest.raises(ValueError, match="Supported: low, medium"):
            _ = [
                ev
                async for ev in remote.run_stream(
                    RunRequest(thread_id="t-http", prompt="bad", reasoning_effort="xhigh")
                )
            ]
        assert "t-http" not in remote._cancel_flags

        once_events = [
            ev
            async for ev in remote.run_stream(
                RunRequest(
                    thread_id="t-http",
                    prompt="multi step",
                    model_override="probe:review",
                    reasoning_effort="high",
                    context_window=96000,
                )
            )
        ]
        assert once_events[-1].type == EventType.RUN_FINISHED
        assert len(calls) == 2
        assert all(c.model_id == "review" and c.thinking == "high" for c in calls)
        windows = [
            ev.content["windowTokens"]
            for ev in once_events
            if isinstance(ev, ActivitySnapshotEvent)
            and ev.activity_type == ACTIVITY_CONTEXT_USAGE
            and isinstance(ev.content.get("windowTokens"), int)
        ]
        assert windows[-1] == 96000

        calls.clear()
        default_events = [
            ev
            async for ev in remote.run_stream(RunRequest(thread_id="t-http", prompt="default next"))
        ]
        assert default_events[-1].type == EventType.RUN_FINISHED
        assert len(calls) == 1
        assert calls[0].model_id == "daily"
        assert calls[0].thinking == "medium"

        compacted = await remote.compact_session("t-http", keep_recent_messages=0)
        assert compacted.compacted is True

        async def _slow_turn() -> list[BaseEvent]:
            return [
                ev
                async for ev in remote.run_stream(
                    RunRequest(thread_id="t-busy", prompt="hold", model_override="probe:slow")
                )
            ]

        slow_task = asyncio.create_task(_slow_turn())
        await plugin.started.wait()
        with pytest.raises(ConcurrentRunError):
            _ = [ev async for ev in remote.run_stream(RunRequest(thread_id="t-busy", prompt="dup"))]
        gate.set()
        done = await slow_task
        assert done[-1].type == EventType.RUN_FINISHED
