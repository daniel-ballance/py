"""Lifecycle integration tests for Code Mode REPL steering, restart, cancel, and cleanup."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import ActivitySnapshotEvent, CustomEvent, EventType
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, InMemoryStepStore, RunRecord

from py_agent.core.session import LocalRuntime
from py_agent.core.session.branching import ForkContext, fork_session_checkpoint
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.protocol import EVENT_STEERED, RunRequest, SteerRequest
from tests.repl_store_helpers import (
    ScriptedCodeModel,
    assert_undefined,
    repl_settings,
    run_snippet,
)


def _build_steering_model(
    tool_outputs: list[str],
    seen_prompts: list[str],
) -> FunctionModel:
    steps: list[str | None] = [
        (
            "VALUE = 12\n"
            "def bump(x):\n"
            "    return VALUE + x\n"
            "await shell(command='until [ -f release_steer ]; do sleep 0.02; done')\n"
            "bump(3)"
        ),
        "VALUE = bump(8)\nVALUE",
        None,
        "bump(5)",
        None,
    ]
    index = 0

    async def stream(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal index
        seen_prompts.append(str(messages[-1]))
        tool_outputs.extend(
            str(part.content)
            for part in messages[-1].parts
            if isinstance(part, ToolReturnPart) and part.tool_name == "run_code"
        )
        code = steps[index]
        index += 1
        if code is not None:
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        else:
            yield "done"

    return FunctionModel(stream_function=stream)


@pytest.mark.integration
async def test_mid_turn_steering_preserves_and_persists_repl_state(tmp_path: Path) -> None:
    ready = asyncio.Event()
    tool_outputs: list[str] = []
    seen_prompts: list[str] = []
    model = _build_steering_model(tool_outputs, seen_prompts)
    async with LocalRuntime(repl_settings(tmp_path), model=model) as runtime:

        async def _drive() -> list[object]:
            events = []
            async for event in runtime.run_stream(
                RunRequest(thread_id="steer-t", prompt="initial", run_id="r1")
            ):
                if (
                    isinstance(event, ActivitySnapshotEvent)
                    and event.content.get("toolName") == "shell"
                ):
                    ready.set()
                events.append(event)
            return events

        task = asyncio.create_task(_drive())
        try:
            await asyncio.wait_for(ready.wait(), 5)
            assert await runtime.steer(
                "steer-t", SteerRequest(id="s1", prompt="continue with VALUE")
            )
        finally:
            (tmp_path / "release_steer").write_text("go", encoding="utf-8")
        events = await task
        assert any(isinstance(e, CustomEvent) and e.name == EVENT_STEERED for e in events)
        assert "continue with VALUE" in seen_prompts[1]
        assert "15" in tool_outputs[0]
        assert "20" in tool_outputs[1]

        turn2_events = [
            ev async for ev in runtime.run_stream(RunRequest(thread_id="steer-t", prompt="turn 2"))
        ]
        assert turn2_events[-1].type == EventType.RUN_FINISHED, turn2_events[-1]
        assert "25" in tool_outputs[2]


@pytest.mark.integration
async def test_restart_true_resets_and_failed_restart_forgets_state(tmp_path: Path) -> None:
    model = ScriptedCodeModel()
    async with LocalRuntime(repl_settings(tmp_path), model=model) as runtime:
        assert "100" in await run_snippet(runtime, model, "t-reset", "x = 100\nx")
        assert runtime._bindings.tools.repl_store.has_state("t-reset")
        assert "7" in await run_snippet(runtime, model, "t-reset", "y = 7\ny", restart=True)
        assert_undefined(await run_snippet(runtime, model, "t-reset", "x"), "x")
        assert "7" in await run_snippet(runtime, model, "t-reset", "y")
        bad_out = await run_snippet(runtime, model, "t-reset", "def broken(:", restart=True)
        assert "SyntaxError" in bad_out or "invalid" in bad_out.lower()
        assert not runtime._bindings.tools.repl_store.has_state("t-reset")
        assert_undefined(await run_snippet(runtime, model, "t-reset", "y"), "y")


@pytest.mark.integration
async def test_cancellation_after_snippet_and_mid_snippet(tmp_path: Path) -> None:
    model = ScriptedCodeModel()
    async with LocalRuntime(repl_settings(tmp_path), model=model) as runtime:
        assert "10" in await run_snippet(runtime, model, "t-cancel", "a = 10\na")

        model.after_tool_return = asyncio.Event()
        model.resume_after_return = asyncio.Event()
        model.queue.append(("a = 20\na", False))

        async def _run_and_drain() -> None:
            async for _ in runtime.run_stream(RunRequest(thread_id="t-cancel", prompt="update a")):
                pass

        task = asyncio.create_task(_run_and_drain())
        await asyncio.wait_for(model.after_tool_return.wait(), 5)
        assert runtime.cancel("t-cancel")
        model.resume_after_return.set()
        await task
        model.after_tool_return = None
        model.resume_after_return = None

        assert "20" in await run_snippet(runtime, model, "t-cancel", "a")

        shell_started = asyncio.Event()
        model.queue.append(("a = 999\nawait shell(command='sleep 10')\na", False))

        async def _run_mid_snippet() -> None:
            async for event in runtime.run_stream(
                RunRequest(thread_id="t-cancel", prompt="slow snippet")
            ):
                if (
                    isinstance(event, ActivitySnapshotEvent)
                    and event.content.get("toolName") == "shell"
                ):
                    shell_started.set()

        slow_task = asyncio.create_task(_run_mid_snippet())
        await asyncio.wait_for(shell_started.wait(), 5)
        assert runtime.cancel("t-cancel")
        await slow_task

        assert "20" in await run_snippet(runtime, model, "t-cancel", "a")


@pytest.mark.integration
async def test_delete_fork_reload_close_and_compaction_lifecycle(tmp_path: Path) -> None:
    model = ScriptedCodeModel()
    settings = repl_settings(tmp_path)
    async with LocalRuntime(settings, model=model) as runtime:
        assert "11" in await run_snippet(runtime, model, "parent", "v = 11\nv")
        assert "22" in await run_snippet(runtime, model, "other", "v = 22\nv")
        fork = await runtime.fork_session("parent")
        assert not runtime._bindings.tools.repl_store.has_state(fork.thread_id)
        assert_undefined(await run_snippet(runtime, model, fork.thread_id, "v"), "v")
        assert "33" in await run_snippet(runtime, model, fork.thread_id, "v = 33\nv")
        assert "11" in await run_snippet(runtime, model, "parent", "v")
        checkpoint = await runtime.catalog.latest_checkpoint("parent")
        assert checkpoint is not None
        cp_fork = await runtime.catalog.fork_checkpoint("parent", checkpoint)
        assert_undefined(await run_snippet(runtime, model, cp_fork.thread_id, "v"), "v")
        assert await runtime.catalog.delete_session(fork.thread_id)
        assert not runtime._bindings.tools.repl_store.has_state(fork.thread_id)
        assert runtime._bindings.tools.repl_store.has_state("parent")
        assert "11" in await run_snippet(runtime, model, "parent", "v")
        assert await runtime.catalog.delete_session("other")
        assert not runtime._bindings.tools.repl_store.has_state("other")
        await runtime.compact_session("parent", keep_recent_messages=1)
        assert "11" in await run_snippet(runtime, model, "parent", "v")
        old_store = runtime._bindings.tools.repl_store
        await runtime.catalog.reload()
        assert len(old_store) == 0
        assert not runtime._bindings.tools.repl_store.has_state("parent")
        assert_undefined(await run_snippet(runtime, model, "parent", "v"), "v")
        assert "44" in await run_snippet(runtime, model, "parent", "v = 44\nv")
        active_store = runtime._bindings.tools.repl_store
        assert active_store.has_state("parent")
    assert len(active_store) == 0


@pytest.mark.integration
async def test_failed_fork_invokes_discard_repl_cleanup() -> None:
    raw = InMemoryStepStore()
    await raw.register_run(RunRecord(run_id="r1", conversation_id="p1", agent_name="py"))
    await raw.save_snapshot(
        ContinuableSnapshot(
            run_id="r1",
            step_index=0,
            messages=[
                ModelRequest(parts=[UserPromptPart("hi")]),
                ModelResponse(parts=[TextPart("hello")], run_id="r1"),
            ],
            conversation_id="p1",
            agent_name="py",
            state="complete",
        )
    )

    class _FailingStore(InMemoryStepStore):
        async def save_snapshot(self, snapshot: ContinuableSnapshot) -> None:
            _ = snapshot
            msg = "publish failure"
            raise RuntimeError(msg)

    discarded: list[str] = []
    ctx = ForkContext(
        _FailingStore(),
        raw,
        MemoryWriterCoordinator.for_store(raw),
        "inst-1",
        (),
        None,
        lambda _t: False,
        discarded.append,
    )
    with pytest.raises(RuntimeError, match="publish failure"):
        await fork_session_checkpoint(ctx, "p1")
    assert len(discarded) == 2
    assert discarded[0] == discarded[1]
