"""Active steering crosses the next model boundary without starting another run."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import ActivitySnapshotEvent, CustomEvent, RunFinishedEvent, UserMessage
from pydantic_ai.messages import ModelMessage, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime, create_step_store, load_thread_history
from py_agent.interfaces.http import RemoteHttpRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import Composer, SystemNoticeCard, UserMessageCard
from py_agent.protocol import EVENT_STEERED, RunRequest, SteerRequest


@pytest.mark.integration
@pytest.mark.parametrize("tool", [True, False])
@pytest.mark.parametrize("mode", ["one-at-a-time", "all"])
async def test_steering_at_request_boundary(tmp_path: Path, *, tool: bool, mode) -> None:
    ready, release = asyncio.Event(), asyncio.Event()
    inputs = []
    (tmp_path / "note").write_text("right workspace")

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        inputs.append(
            [p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)]
        )
        if len(inputs) > 1:
            yield "changed"
        elif tool:
            code = "await shell(command='sleep 0.3')"
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield "first"
            ready.set()
            await release.wait()
            yield " response"

    settings = PySettings(
        workspace=tmp_path, enabled_plugins=(), steering_mode=mode, project_trusted=True
    )
    model = FunctionModel(stream_function=stream)
    change = SteerRequest(id="a", prompt="change")
    async with LocalRuntime(settings, model=model) as runtime:

        async def drive():
            events = []
            async for event in runtime.run_stream(
                RunRequest(thread_id="t", prompt="initial", run_id="r")
            ):
                if (
                    isinstance(event, ActivitySnapshotEvent)
                    and event.content.get("toolName") == "shell"
                ):
                    ready.set()
                events.append(event)
            return events

        task = asyncio.create_task(drive())
        await asyncio.wait_for(ready.wait(), 5)
        assert not await runtime.steer("other", change)
        assert not await runtime.steer("t", change.model_copy(update={"run_id": "old"}))
        assert await runtime.steer("t", change)
        assert await runtime.steer("t", change)
        assert await runtime.steer("t", SteerRequest(id="b", prompt="withdraw"))
        assert await runtime.steer("t", SteerRequest(id="b", prompt=None))
        assert not await runtime.steer("t", SteerRequest(id="b", prompt=None))
        assert await runtime.steer(
            "t", SteerRequest(id="c", prompt="read @note", file_references=("note",))
        )
        release.set()
        events = await task
        assert len(inputs) == (2 if mode == "all" else 3), (inputs, events)
        if mode == "one-at-a-time":
            assert inputs[1] == ["initial", "change"]
        assert inputs[1][:2] == ["initial", "change"]
        assert "right workspace" in inputs[-1][-1]
        assert [
            SteerRequest.model_validate(e.value).id
            for e in events
            if isinstance(e, CustomEvent) and e.name == EVENT_STEERED
        ] == ["a", "c"], events
        assert sum(isinstance(e, RunFinishedEvent) for e in events) == 1
        assert not await runtime.steer("t", change)
        assert (await runtime.list_sessions())[0].run_count == 1
        assert (await runtime.list_sessions())[0].latest_prompt == "read @note"
        fork = await runtime.fork_session("t")
    async with LocalRuntime(settings, model=model) as runtime:
        for key in ("t", fork.thread_id):
            await _assert_model_prompts(runtime, settings, key, inputs[-1])


async def _assert_model_prompts(runtime, settings, key, expected):
    history = await runtime.load_messages_snapshot(key)
    assert [m.content for m in history.messages if isinstance(m, UserMessage)] == [
        "initial",
        "change",
        "read @note",
    ]
    stored = await load_thread_history(create_step_store(settings), key)
    assert [
        part.content
        for message in stored or []
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ] == expected


@pytest.mark.integration
@pytest.mark.parametrize("provider", ["claude", "google-ai"])
async def test_bridge_interrupts_for_same_session_followup(tmp_path: Path, provider: str) -> None:
    started = asyncio.Event()

    async def stream(messages, info) -> AsyncIterator[str]:
        if messages[-1].parts[-1].content == "redirect":
            yield "continued"
        else:
            started.set()
            await asyncio.sleep(10)
            yield "should not finish"

    settings = PySettings(workspace=tmp_path, model=f"{provider}:fixture", enabled_plugins=())
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:

        async def run(prompt: str):
            return [ev async for ev in runtime.run_stream(RunRequest(thread_id="t", prompt=prompt))]

        task = asyncio.create_task(run("start"))
        await asyncio.wait_for(started.wait(), 3)
        assert not await runtime.steer("t", SteerRequest(id="one", prompt="redirect"))
        await asyncio.wait_for(task, 3)
        assert "continued" in str(await run("redirect"))


@pytest.mark.integration
async def test_late_steering_declined_after_final_response(tmp_path: Path) -> None:
    async def stream(messages, info) -> AsyncIterator[str]:
        yield "done"

    settings = PySettings(workspace=tmp_path, enabled_plugins=(), project_trusted=True)
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        async for ev in runtime.run_stream(RunRequest(thread_id="t", prompt="go")):
            if isinstance(ev, RunFinishedEvent):
                assert not await runtime.steer("t", SteerRequest(id="late", prompt="next"))


@pytest.mark.tui
@pytest.mark.parametrize("outcome", ["accept", "late", "disconnect"])
async def test_edit_and_recover_live_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    received = []

    async def stream(messages, info) -> AsyncIterator[str]:
        received.append(messages[-1].parts[-1].content)
        started.set()
        await release.wait()
        yield "answer"

    async def unavailable(thread_id, request):
        if outcome == "disconnect":
            raise OSError
        return False

    settings = PySettings(workspace=tmp_path, enabled_plugins=(), project_trusted=True)
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream))
    app = PyApp(runtime, settings)
    async with app.run_test() as pilot:
        composer = app.query_one(Composer)

        async def send(text: str) -> None:
            composer.load_text(text)
            await pilot.press("enter")

        await send("start")
        await asyncio.wait_for(started.wait(), 3)
        await send("draft")
        await send("/queue")
        assert "Steering · draft" in str(app.query(SystemNoticeCard).last().render())
        await pilot.press("alt+up")
        assert composer.text == "draft"
        await send("remove")
        await send("/queue clear")
        assert app._turn_state.pending_steers == 0
        if outcome != "accept":
            monkeypatch.setattr(runtime, "steer", unavailable)
        if outcome == "late":
            composer.load_text("follow")
            await pilot.press("alt+enter")
            await send("redirect")
            await send("second")
            expected = ["start", "redirect", "second", "follow"]
        else:
            await send("redirect")
            expected = ["start", "redirect"]
        if outcome == "disconnect":
            await pilot.press("alt+up")
            assert app._turn_state.pending_steers == 1
        release.set()
        for _ in range(4):
            if app._active_task:
                await app._active_task
            await pilot.pause()
        assert received == expected
        assert len(app.query(UserMessageCard)) == len(expected)
        assert app._turn_state.pending_steers == 0
        assert not app._queued_prompts


async def test_remote_cancel_only_targets_the_active_turn() -> None:
    calls = []

    async def unreachable(request: httpx2.Request):
        calls.append(request.url.path)
        msg = "disconnect"
        raise httpx2.ConnectError(msg)

    remote = RemoteHttpRuntime("http://test")
    assert not remote.cancel("idle")
    with pytest.raises(RuntimeError, match="async with"):
        await remote.steer("idle", SteerRequest(id="id", prompt="change"))
    await remote._post_cancel("idle")
    async with httpx2.AsyncClient(
        base_url="http://test", transport=httpx2.MockTransport(unreachable)
    ) as client:
        remote._client = client
        flag = remote._cancel_flags["active"] = asyncio.Event()
        assert remote.cancel("active")
        assert flag.is_set()
        await asyncio.gather(*remote._background_tasks)
    assert calls == ["/sessions/active/cancel"]


@pytest.mark.integration
async def test_withdraw_head_promotes_next_held_steer(tmp_path: Path):
    started, release = asyncio.Event(), asyncio.Event()
    received = []

    async def stream(messages, info):
        received.append(messages[-1].parts[-1].content)
        started.set()
        await release.wait()
        yield "ok"

    settings = PySettings(workspace=tmp_path, enabled_plugins=(), project_trusted=True)
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:

        async def drive():
            event = None
            async for event in runtime.run_stream(RunRequest(thread_id="work", prompt="begin")):
                if isinstance(event, CustomEvent) and event.name == EVENT_STEERED:
                    await asyncio.sleep(0.05)
            assert isinstance(event, RunFinishedEvent)

        task = asyncio.create_task(drive())
        await asyncio.wait_for(started.wait(), 3)
        for item in ("first", "second", "third", "second"):
            assert await runtime.steer("work", SteerRequest(id=item, prompt=item))
        assert not await runtime.steer("work", SteerRequest(id="second", prompt="different"))
        assert await runtime.steer("work", SteerRequest(id="first", prompt=None))
        release.set()
        await asyncio.wait_for(task, 5)
        assert received == ["begin", "second", "third"]
