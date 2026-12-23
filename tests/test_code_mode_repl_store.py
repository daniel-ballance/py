"""Tests for conversation-scoped in-memory Code Mode REPL persistence and lifecycle."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import ActivitySnapshotEvent, CustomEvent, EventType
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.step_persistence import (
    ContinuableSnapshot,
    InMemoryStepStore,
    RunRecord,
    SqliteStepStore,
)

from py_agent.config import PySettings
from py_agent.core.agent.tools import (
    InMemoryCodeModeReplStore,
)
from py_agent.core.session import LocalRuntime
from py_agent.core.session.branching import ForkContext, fork_session_checkpoint
from py_agent.core.session.writer_memory import MemoryWriterCoordinator
from py_agent.protocol import EVENT_STEERED, RunRequest, SteerRequest


def _settings(workspace: Path, *, plugins: tuple[str, ...] = ()) -> PySettings:
    return PySettings(
        workspace=workspace,
        enabled_plugins=plugins,
        reasoning_effort=False,
        project_trusted=True,
    )


def _assert_undefined(output: str, name: str) -> None:
    assert "NameError" in output or "unresolved-reference" in output, output
    assert name in output, output


class _ScriptedCodeModel(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=self.stream,
            profile=ModelProfile(context_window=200_000),
        )
        self.history: list[list[ModelMessage]] = []
        self.queue: list[tuple[str, bool]] = []
        self.call_index = 0
        self.after_tool_return: asyncio.Event | None = None
        self.resume_after_return: asyncio.Event | None = None

    async def stream(
        self, messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        self.history.append(messages)
        if self.queue:
            code, restart = self.queue.pop(0)
            self.call_index += 1
            payload = {"code": code, **({"restart": True} if restart else {})}
            call = DeltaToolCall(
                name="run_code",
                json_args=json.dumps(payload),
                tool_call_id=f"call_{self.call_index}",
            )
            yield {0: call}
            return
        if self.after_tool_return is not None:
            self.after_tool_return.set()
        if self.resume_after_return is not None:
            await self.resume_after_return.wait()
        yield "Done"


async def _run_snippet(
    runtime: LocalRuntime,
    model: _ScriptedCodeModel,
    thread: str,
    code: str,
    *,
    restart: bool = False,
) -> str:
    model.queue.append((code, restart))
    events = [
        ev async for ev in runtime.run_stream(RunRequest(thread_id=thread, prompt="Run snippet"))
    ]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]
    for message in reversed(model.history[-1]):
        for part in reversed(message.parts):
            if isinstance(part, ToolReturnPart) and part.tool_name == "run_code":
                return str(part.content)
    pytest.fail("No run_code ToolReturnPart found in model history")


@pytest.mark.integration
async def test_multi_turn_persistence_and_conversation_isolation(tmp_path: Path) -> None:
    model = _ScriptedCodeModel()
    async with LocalRuntime(_settings(tmp_path), model=model) as runtime:
        init_code = (
            "import math\nSCALE = 7\ndef combine(n):\n    return int(math.sqrt(n)) * SCALE\n"
            "combine(9)"
        )
        assert "21" in await _run_snippet(runtime, model, "thread-a", init_code)
        assert "40" in await _run_snippet(runtime, model, "thread-a", "SCALE += 3\ncombine(16)")
        out3 = await _run_snippet(
            runtime, model, "thread-a", "import json\njson.dumps({'v': combine(25), 's': SCALE})"
        )
        assert '"v": 50' in out3
        assert '"s": 10' in out3
        _assert_undefined(await _run_snippet(runtime, model, "thread-b", "SCALE"), "SCALE")
        assert "999" in await _run_snippet(runtime, model, "thread-b", "SCALE = 999\nSCALE")
        assert "10" in await _run_snippet(runtime, model, "thread-a", "SCALE")


@pytest.mark.integration
async def test_anonymous_code_mode_runs_do_not_leak_state() -> None:
    store = InMemoryCodeModeReplStore()
    scripts = iter(["secret_val = 42\nsecret_val", "secret_val"])
    results: list[str] = []

    def _model_fn(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        for msg in reversed(messages):
            for part in reversed(msg.parts):
                if isinstance(part, ToolReturnPart) and part.tool_name == "run_code":
                    results.append(str(part.content))
                    return ModelResponse(parts=[TextPart("ok")])
        return ModelResponse(
            parts=[ToolCallPart(tool_name="run_code", args={"code": next(scripts)})]
        )

    agent = Agent(FunctionModel(_model_fn), capabilities=[CodeMode(repl_store=store)])
    await agent.run("first", conversation_id="")
    await agent.run("second", conversation_id="   ")
    assert len(store) == 0
    assert "42" in results[0]
    _assert_undefined(results[1], "secret_val")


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
    async with LocalRuntime(_settings(tmp_path), model=model) as runtime:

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
    model = _ScriptedCodeModel()
    async with LocalRuntime(_settings(tmp_path), model=model) as runtime:
        assert "100" in await _run_snippet(runtime, model, "t-reset", "x = 100\nx")
        assert runtime._bindings.tools.repl_store.has_state("t-reset")
        assert "7" in await _run_snippet(runtime, model, "t-reset", "y = 7\ny", restart=True)
        _assert_undefined(await _run_snippet(runtime, model, "t-reset", "x"), "x")
        assert "7" in await _run_snippet(runtime, model, "t-reset", "y")
        bad_out = await _run_snippet(runtime, model, "t-reset", "def broken(:", restart=True)
        assert "SyntaxError" in bad_out or "invalid" in bad_out.lower()
        assert not runtime._bindings.tools.repl_store.has_state("t-reset")
        _assert_undefined(await _run_snippet(runtime, model, "t-reset", "y"), "y")


@pytest.mark.integration
async def test_cancellation_after_snippet_and_mid_snippet(tmp_path: Path) -> None:
    model = _ScriptedCodeModel()
    async with LocalRuntime(_settings(tmp_path), model=model) as runtime:
        assert "10" in await _run_snippet(runtime, model, "t-cancel", "a = 10\na")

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

        assert "20" in await _run_snippet(runtime, model, "t-cancel", "a")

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

        assert "20" in await _run_snippet(runtime, model, "t-cancel", "a")


@pytest.mark.integration
async def test_delete_fork_reload_close_and_compaction_lifecycle(tmp_path: Path) -> None:
    model = _ScriptedCodeModel()
    settings = _settings(tmp_path)
    async with LocalRuntime(settings, model=model) as runtime:
        assert "11" in await _run_snippet(runtime, model, "parent", "v = 11\nv")
        assert "22" in await _run_snippet(runtime, model, "other", "v = 22\nv")
        fork = await runtime.fork_session("parent")
        assert not runtime._bindings.tools.repl_store.has_state(fork.thread_id)
        _assert_undefined(await _run_snippet(runtime, model, fork.thread_id, "v"), "v")
        assert "33" in await _run_snippet(runtime, model, fork.thread_id, "v = 33\nv")
        assert "11" in await _run_snippet(runtime, model, "parent", "v")
        checkpoint = await runtime.catalog.latest_checkpoint("parent")
        assert checkpoint is not None
        cp_fork = await runtime.catalog.fork_checkpoint("parent", checkpoint)
        _assert_undefined(await _run_snippet(runtime, model, cp_fork.thread_id, "v"), "v")
        assert await runtime.catalog.delete_session(fork.thread_id)
        assert not runtime._bindings.tools.repl_store.has_state(fork.thread_id)
        assert runtime._bindings.tools.repl_store.has_state("parent")
        assert "11" in await _run_snippet(runtime, model, "parent", "v")
        assert await runtime.catalog.delete_session("other")
        assert not runtime._bindings.tools.repl_store.has_state("other")
        await runtime.compact_session("parent", keep_recent_messages=1)
        assert "11" in await _run_snippet(runtime, model, "parent", "v")
        old_store = runtime._bindings.tools.repl_store
        await runtime.catalog.reload()
        assert len(old_store) == 0
        assert not runtime._bindings.tools.repl_store.has_state("parent")
        _assert_undefined(await _run_snippet(runtime, model, "parent", "v"), "v")
        assert "44" in await _run_snippet(runtime, model, "parent", "v = 44\nv")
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


@pytest.mark.integration
async def test_external_writer_and_abandoned_recovery_invalidate_local_repl(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    model_a = _ScriptedCodeModel()
    model_b = _ScriptedCodeModel()

    async with (
        LocalRuntime(settings, model=model_a) as runtime_a,
        LocalRuntime(settings, model=model_b) as runtime_b,
    ):
        assert "77" in await _run_snippet(runtime_a, model_a, "shared-t", "token = 77\ntoken")
        assert runtime_a._bindings.tools.repl_store.has_state("shared-t")

        _assert_undefined(await _run_snippet(runtime_b, model_b, "shared-t", "token"), "token")

        _assert_undefined(await _run_snippet(runtime_a, model_a, "shared-t", "token"), "token")
        assert "88" in await _run_snippet(runtime_a, model_a, "shared-t", "token = 88\ntoken")
        assert "88" in await _run_snippet(runtime_a, model_a, "shared-t", "token")

        outcome = await runtime_b._writers.claim("shared-t", instance_id="dead-writer", kind="turn")
        await runtime_b._writers.mark_pending_recovery(outcome.permit, kind="turn")
        outcome.permit.drop_handle()
        raw_store = SqliteStepStore(database=settings.resolved_session_db)
        await raw_store.register_run(
            RunRecord(run_id="crashed-run", conversation_id="shared-t", agent_name="py")
        )
        call = ToolCallPart(tool_name="run_code", args={"code": "1 + 1"}, tool_call_id="c-crash")
        await raw_store.save_snapshot(
            ContinuableSnapshot(
                run_id="crashed-run",
                step_index=0,
                messages=[
                    ModelRequest(parts=[UserPromptPart("crash")]),
                    ModelResponse(parts=[call], run_id="crashed-run"),
                ],
                conversation_id="shared-t",
                agent_name="py",
                state="interrupted",
            )
        )

        await runtime_a.load_messages_snapshot("shared-t")
        assert not runtime_a._bindings.tools.repl_store.has_state("shared-t")
        _assert_undefined(await _run_snippet(runtime_a, model_a, "shared-t", "token"), "token")

        assert "99" in await _run_snippet(runtime_a, model_a, "shared-t", "token = 99\ntoken")
        pending_claim = await runtime_a._writers.claim(
            "shared-t", instance_id=runtime_a._instance_id, kind="turn"
        )
        await runtime_a._writers.mark_pending_recovery(pending_claim.permit, kind="turn")
        await runtime_a._writers.release(pending_claim.permit, clear_pending=False)
        _assert_undefined(await _run_snippet(runtime_a, model_a, "shared-t", "token"), "token")


@pytest.mark.integration
async def test_local_panel_write_preserves_repl_state(tmp_path: Path) -> None:
    model = _ScriptedCodeModel()
    settings = _settings(tmp_path, plugins=("plan",))
    async with LocalRuntime(settings, model=model) as runtime:
        assert "55" in await _run_snippet(runtime, model, "panel-t", "kept = 55\nkept")
        await runtime.catalog.session_panel("plan", "panel-t", "clear")
        assert runtime._bindings.tools.repl_store.has_state("panel-t")
        assert "55" in await _run_snippet(runtime, model, "panel-t", "kept")
