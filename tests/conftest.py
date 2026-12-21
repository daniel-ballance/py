"""Shared pytest fixtures isolating global `~/.py`, XDG, and Codex config from the host."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx2
import pytest


@pytest.fixture(autouse=True)
def _isolate_user_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "py-home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("PY_OFFLINE_MODELS", "1")


@pytest.fixture
def signed_in_codex(tmp_path: Path) -> Path:
    """Write synthetic Codex sign-in credentials inside the isolated CODEX_HOME."""
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir(parents=True, exist_ok=True)
    auth_path = codex_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "test-access",
                    "refresh_token": "test-refresh",
                    "account_id": "test-account",
                }
            }
        ),
        encoding="utf-8",
    )
    return auth_path


def _asgi_scope(request: httpx2.Request) -> dict[str, Any]:
    raw_path, _, query = request.url.raw_path.partition(b"?")
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": request.method,
        "headers": [(k.lower(), v) for k, v in request.headers.raw],
        "scheme": request.url.scheme,
        "path": request.url.path,
        "raw_path": raw_path,
        "query_string": query,
        "server": (request.url.host, request.url.port),
        "client": ("127.0.0.1", 123),
        "root_path": "",
    }


class _QueueByteStream(httpx2.AsyncByteStream):
    def __init__(self, queue: asyncio.Queue[bytes | None], task: asyncio.Task[None]) -> None:
        self._queue = queue
        self._task = task

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while (chunk := await self._queue.get()) is not None:
            yield chunk
        await self._task

    async def aclose(self) -> None:
        if not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task


class _StreamingASGITransport(httpx2.AsyncBaseTransport):
    def __init__(self, app: Any) -> None:
        self._app = app

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        body = await request.aread()
        sent_req, done, headers_ready = False, asyncio.Event(), asyncio.Event()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        response_meta: list[Any] = [500, []]

        async def receive() -> dict[str, Any]:
            nonlocal sent_req
            if sent_req:
                await done.wait()
                return {"type": "http.disconnect"}
            sent_req = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                response_meta[:] = [int(message["status"]), list(message.get("headers", []))]
                headers_ready.set()
                return
            if message["type"] == "http.response.body":
                if (chunk := message.get("body", b"")) and request.method != "HEAD":
                    await queue.put(bytes(chunk))
                if not message.get("more_body", False):
                    done.set()
                    await queue.put(None)

        async def run_app() -> None:
            try:
                await self._app(_asgi_scope(request), receive, send)
            finally:
                done.set()
                headers_ready.set()
                await queue.put(None)

        task = asyncio.create_task(run_app())
        await headers_ready.wait()
        return httpx2.Response(
            response_meta[0], headers=response_meta[1], stream=_QueueByteStream(queue, task)
        )


@pytest.fixture
def streaming_asgi_transport() -> Callable[[Any], httpx2.AsyncBaseTransport]:
    """Return a factory creating an incremental-streaming ASGI transport for httpx2."""
    return _StreamingASGITransport
