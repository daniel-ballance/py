"""Tests for HTTP 409/checkpoint/disconnect and headless CLI busy exit-1 contracts."""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Self, cast

import httpx2
import pytest
from ag_ui.core import EventType, RunFinishedEvent
from ag_ui.encoder import EventEncoder
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.cli import run_headless
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.http.events import encode_events
from py_agent.protocol import (
    AgentRuntime,
    CheckpointRef,
    ConcurrentRunError,
    RunRequest,
    SessionCheckpoints,
)


def _settings(workspace: Path, *, session_db: Path | None = None) -> PySettings:
    return PySettings(
        workspace=workspace,
        session_db=session_db,
        enabled_plugins=("plan", "recall"),
        reasoning_effort=False,
    )


def _echo_model(reply: str = "ok") -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


async def _collect(runtime: LocalRuntime, thread_id: str, prompt: str = "hi") -> None:
    events = [ev async for ev in runtime.run_stream(RunRequest(thread_id=thread_id, prompt=prompt))]
    assert events[-1].type == EventType.RUN_FINISHED


async def test_http_conflict_and_remote_checkpoint_fork(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws)
    started, release = asyncio.Event(), asyncio.Event()
    block_next = False

    async def _model(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        if block_next:
            started.set()
            await release.wait()
        yield "reply"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_model)) as rt:
        await _collect(rt, "http-t", "seed")
        transport = httpx2.ASGITransport(app=create_http_app(rt), raise_app_exceptions=False)
        async with RemoteHttpRuntime("http://testserver", transport=transport) as remote:
            assert isinstance(remote.catalog, SessionCheckpoints)
            cp = await remote.catalog.latest_checkpoint("http-t")
            assert cp is not None
            assert await remote.catalog.latest_checkpoint("missing-thread") is None
            async with httpx2.AsyncClient(
                transport=transport, base_url="http://testserver", timeout=10.0
            ) as raw:
                both_bad = await raw.post(
                    "/sessions/http-t/fork",
                    json={"run_id": cp.run_id, "checkpoint": cp.model_dump(mode="json")},
                )
                assert both_bad.status_code == 400
                unused = rt.run_stream(RunRequest(thread_id="unused-lazy", prompt="never"))
                assert "unused-lazy" not in rt._turns
                aclose = getattr(unused, "aclose", None)
                assert callable(aclose)
                await aclose()
                block_next = True
                holder = asyncio.create_task(_collect(rt, "http-t", "hold"))
                await started.wait()
                busy_http = await raw.post(
                    "/agent", json={"thread_id": "http-t", "prompt": "collide-raw"}
                )
                assert busy_http.status_code == 409
                assert "busy" in busy_http.json()["error"].lower()
            with pytest.raises(ConcurrentRunError, match="busy"):
                async for _ in remote.run_stream(RunRequest(thread_id="http-t", prompt="collide")):
                    pass
            with pytest.raises(ConcurrentRunError):
                await remote.catalog.session_panel("plan", "http-t", "clear")
            forked = await remote.catalog.fork_checkpoint("http-t", cp, label="Remote Fork")
            assert forked.parent_thread_id == "http-t"
            assert forked.label == "Remote Fork"
            with pytest.raises(LookupError):
                await remote.catalog.fork_checkpoint(
                    "http-t",
                    CheckpointRef(
                        run_id=cp.run_id,
                        step_index=999,
                        timestamp=cp.timestamp,
                        idempotency_key="nope",
                    ),
                )
            release.set()
            await holder


async def test_sse_disconnect_deterministically_closes_runtime_stream() -> None:
    closed = False

    async def _cancellable_stream() -> AsyncIterator[RunFinishedEvent]:
        nonlocal closed
        try:
            yield RunFinishedEvent(type=EventType.RUN_FINISHED, thread_id="d", run_id="r")
            await asyncio.sleep(30)
        finally:
            closed = True

    s = _cancellable_stream()
    first = await anext(s)
    enc = encode_events(s, first, EventEncoder(accept="text/event-stream"))
    assert await anext(enc)
    await enc.aclose()
    assert closed is True


async def test_cli_headless_print_and_json_return_exit_1_on_busy_without_stdout(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    settings = _settings(ws)
    started, release = asyncio.Event(), asyncio.Event()

    async def _blocked(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        started.set()
        await release.wait()
        yield "done"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_blocked)) as holder_rt:
        task = asyncio.create_task(_collect(holder_rt, "cli-busy", "first"))
        await started.wait()
        for json_events in (False, True):
            out, err = io.StringIO(), io.StringIO()
            competing = LocalRuntime(settings, model=_echo_model("nope"))
            code = await run_headless(
                competing,
                RunRequest(thread_id="cli-busy", prompt="collide"),
                json_events=json_events,
                stdout=out,
                stderr=err,
            )
            assert code == 1
            assert out.getvalue() == ""
            assert "Error:" in err.getvalue()
            assert "busy" in err.getvalue().lower()
        release.set()
        await task


class _NoCheckpointCatalog:
    async def list_models(self) -> list[object]:
        return []

    async def rename_session(self, thread_id: str, label: str) -> object:
        _ = thread_id
        raise ValueError(label)

    async def delete_session(self, thread_id: str) -> bool:
        _ = thread_id
        return False

    async def reload(self) -> object:
        err_msg = "nope"
        raise RuntimeError(err_msg)


class _NoCheckpointRuntime:
    catalog = _NoCheckpointCatalog()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def fork_session(
        self, thread_id: str, *, run_id: str | None = None, label: str | None = None
    ) -> object:
        _ = (thread_id, run_id, label)
        err_msg = "busy fork"
        raise ConcurrentRunError(err_msg)


async def test_http_routes_without_checkpoints_and_error_status_mapping() -> None:
    fake_rt = cast("AgentRuntime", _NoCheckpointRuntime())
    transport = httpx2.ASGITransport(app=create_http_app(fake_rt))
    cp = CheckpointRef(run_id="r1", step_index=0, timestamp="2026-12-01T12:00:00Z")
    async with httpx2.AsyncClient(
        transport=transport, base_url="http://testserver", timeout=10.0
    ) as client:
        assert (await client.get("/sessions/t1/checkpoint")).status_code == 404
        assert (
            await client.post("/sessions/t1/fork", json={"checkpoint": cp.model_dump(mode="json")})
        ).status_code == 404
        assert (await client.post("/sessions/t1/fork", json={})).status_code == 409

    routes = {
        "/info": (200, {"thread_id": "", "model": "m", "workspace": "/", "skills_count": 0}),
        "/skills": (200, []),
        "/sessions/conflict/fork": (409, {"error": "busy"}),
        "/sessions/bad/fork": (400, {"error": "bad fork"}),
    }

    async def _fake_handler(request: httpx2.Request) -> httpx2.Response:
        status, body = routes.get(request.url.path, (404, {"error": "missing"}))
        return httpx2.Response(status, json=body)

    async with RemoteHttpRuntime(
        "http://mock", transport=httpx2.MockTransport(_fake_handler)
    ) as rt:
        assert await rt.catalog.latest_checkpoint("missing") is None
        with pytest.raises(ConcurrentRunError, match="busy"):
            await rt.fork_session("conflict")
        with pytest.raises(ValueError, match="bad fork"):
            await rt.fork_session("bad")
        with pytest.raises(ConcurrentRunError, match="busy"):
            await rt.catalog.fork_checkpoint("conflict", cp)
        with pytest.raises(ValueError, match="bad fork"):
            await rt.catalog.fork_checkpoint("bad", cp)
