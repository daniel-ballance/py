"""Built-wheel live driver for cross-process TUI busy-session modal and checkpoint fork flows."""

import asyncio
import json
import sys
import tempfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import httpx2
from ag_ui.core import EventType
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from textual.pilot import Pilot

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.modals.busy_modal import BusySessionModal
from py_agent.interfaces.tui.session.busy import STAYED_NOTICE
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    Composer,
    SystemNoticeCard,
    UserMessageCard,
)
from py_agent.protocol import RunRequest

_HOLDER_SCRIPT = """
import asyncio
import sys
from pathlib import Path
from pydantic_ai.models.function import FunctionModel
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest

async def main() -> None:
    ws, db, tid, ready, release = (
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        Path(sys.argv[4]),
        Path(sys.argv[5]),
    )
    block = False

    async def model(_messages, _info):
        if block:
            ready.write_text("ready", encoding="utf-8")
            while not release.exists():
                await asyncio.sleep(0.05)
            yield "holder finished"
            return
        yield "seed reply"

    settings = PySettings(
        workspace=ws,
        session_db=db,
        enabled_plugins=("plan", "recall"),
        reasoning_effort=False,
    )
    async with LocalRuntime(settings, model=FunctionModel(stream_function=model)) as rt:
        async for _ in rt.run_stream(RunRequest(thread_id=tid, prompt="seed prompt")):
            pass
        block = True
        async for _ in rt.run_stream(RunRequest(thread_id=tid, prompt="holder live turn")):
            pass

asyncio.run(main())
"""


def _settings(workspace: Path, session_db: Path) -> PySettings:
    return PySettings(
        workspace=workspace,
        session_db=session_db,
        enabled_plugins=("plan", "recall"),
        reasoning_effort=False,
    )


def _echo_model(reply: str) -> FunctionModel:
    async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield reply

    return FunctionModel(stream_function=_stream)


def _notices(app: PyApp) -> list[str]:
    return [str(card.render()) for card in app.query(SystemNoticeCard)]


def _user_prompts(app: PyApp) -> list[str]:
    return [card.prompt for card in app.query(UserMessageCard)]


def _assistant_texts(app: PyApp) -> list[str]:
    return [view.full_text for view in app.query(AssistantMessageView)]


async def _wait_for(
    predicate: Callable[[], bool], pilot: Pilot[str | None], *, attempts: int = 120
) -> None:
    for _ in range(attempts):
        await pilot.pause(0.03)
        if predicate():
            return
    msg = "Timed out waiting for TUI busy-session condition"
    raise AssertionError(msg)


async def _wait_for_file(path: Path, *, timeout_seconds: float = 15.0) -> None:
    steps = int(timeout_seconds / 0.05)
    for _ in range(steps):
        if await asyncio.to_thread(path.exists):
            return
        await asyncio.sleep(0.05)
    msg = f"Timed out waiting for holder signal file: {path}"
    raise AssertionError(msg)


async def _run_cross_process_local_fork(ws: Path, db: Path) -> dict[str, object]:
    ready = ws / "holder.ready"
    release = ws / "holder.release"
    thread_id = "writer-shared"
    holder = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        _HOLDER_SCRIPT,
        str(ws),
        str(db),
        thread_id,
        str(ready),
        str(release),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        await _wait_for_file(ready)
        settings = _settings(ws, db)
        rt2 = LocalRuntime(settings, model=_echo_model("child reply ok"))
        app = PyApp(rt2, settings, thread_id=thread_id)
        async with app.run_test(size=(100, 30)) as pilot:
            await _wait_for(lambda: _user_prompts(app) == ["seed prompt"], pilot)
            composer = app.query_one("#composer", Composer)
            composer.focus()
            composer.load_text("cross-process draft")
            await pilot.press("enter")
            await _wait_for(lambda: isinstance(app.screen, BusySessionModal), pilot)
            assert _user_prompts(app) == ["seed prompt"]

            await pilot.press("escape")
            await _wait_for(lambda: STAYED_NOTICE in _notices(app), pilot)
            assert composer.text == "cross-process draft"

            await pilot.press("enter")
            await _wait_for(lambda: isinstance(app.screen, BusySessionModal), pilot)
            await pilot.press("down", "enter")
            await _wait_for(
                lambda: "child reply ok" in " ".join(_assistant_texts(app)),
                pilot,
            )
            await _wait_for(lambda: not composer.has_class("running"), pilot)
            fork_notices = [n for n in _notices(app) if n.startswith(f"Forked {thread_id} -> ")]
            assert len(fork_notices) == 1
            assert _user_prompts(app) == ["seed prompt", "cross-process draft"]
    finally:
        await asyncio.to_thread(release.write_text, "go", encoding="utf-8")
        _, stderr_bytes = await asyncio.wait_for(holder.communicate(), timeout=20.0)
    if holder.returncode != 0:
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        msg = f"Holder process failed ({holder.returncode}): {stderr}"
        raise AssertionError(msg)

    async with LocalRuntime(_settings(ws, db), model=_echo_model("check")) as check_rt:
        sessions = await check_rt.list_sessions()
    counts = {item.thread_id: item.run_count for item in sessions}
    child_ids = [item.thread_id for item in sessions if item.parent_thread_id == thread_id]
    assert counts.get(thread_id) == 2
    assert len(child_ids) == 1
    assert counts.get(child_ids[0]) == 2
    return {
        "parent_thread_id": thread_id,
        "child_thread_id": child_ids[0],
        "parent_runs": counts[thread_id],
        "child_runs": counts[child_ids[0]],
        "holder_exit_code": holder.returncode,
    }


async def _run_remote_busy_compact_fork(ws: Path, db: Path) -> dict[str, object]:
    settings = _settings(ws, db)
    started, release = asyncio.Event(), asyncio.Event()
    block_next = False

    async def _server_model(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        if block_next:
            started.set()
            await release.wait()
        yield "remote ok"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=_server_model)) as local:
        events = [
            ev
            async for ev in local.run_stream(
                RunRequest(thread_id="http-shared", prompt="seed remote")
            )
        ]
        assert events[-1].type == EventType.RUN_FINISHED
        transport = httpx2.ASGITransport(app=create_http_app(local))
        block_next = True

        async def _hold() -> None:
            async for _ in local.run_stream(
                RunRequest(thread_id="http-shared", prompt="hold remote")
            ):
                pass

        holder = asyncio.create_task(_hold())
        await started.wait()
        try:
            remote = RemoteHttpRuntime("http://testserver", transport=transport)
            app = PyApp(remote, settings, thread_id="http-shared")
            async with app.run_test(size=(100, 30)) as pilot:
                await _wait_for(lambda: _user_prompts(app) == ["seed remote"], pilot)
                composer = app.query_one("#composer", Composer)
                composer.focus()
                composer.load_text("/compact keep facts")
                await pilot.press("enter")
                await _wait_for(lambda: isinstance(app.screen, BusySessionModal), pilot)
                await pilot.press("down", "enter")
                await _wait_for(
                    lambda: any("compact" in n.lower() for n in _notices(app)),
                    pilot,
                )
                fork_notices = [n for n in _notices(app) if n.startswith("Forked http-shared -> ")]
                assert len(fork_notices) == 1
        finally:
            release.set()
            await holder
        sessions = await local.list_sessions()
    child_ids = [item.thread_id for item in sessions if item.parent_thread_id == "http-shared"]
    assert len(child_ids) == 1
    return {
        "parent_thread_id": "http-shared",
        "child_thread_id": child_ids[0],
    }


async def _main() -> None:
    with tempfile.TemporaryDirectory(prefix="py-writer-live-") as raw_tmp:
        root = Path(raw_tmp)
        local_ws = root / "local-ws"
        remote_ws = root / "remote-ws"
        local_ws.mkdir()
        remote_ws.mkdir()
        local_proof = await _run_cross_process_local_fork(local_ws, root / "local.db")
        remote_proof = await _run_remote_busy_compact_fork(remote_ws, root / "remote.db")
    print(
        json.dumps(
            {
                "passed": True,
                "local_cross_process": local_proof,
                "remote_http_compact": remote_proof,
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(_main())
