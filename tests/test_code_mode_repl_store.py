"""Tests for conversation-scoped in-memory Code Mode REPL persistence and lifecycle."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import EventType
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
from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.core.agent.tools import (
    InMemoryCodeModeReplStore,
)
from py_agent.core.session import LocalRuntime
from py_agent.plugins.builtin.delegation import DelegationSession
from py_agent.protocol import RunRequest
from tests.repl_store_helpers import (
    ScriptedCodeModel,
    assert_undefined,
    repl_settings,
    run_snippet,
)


@pytest.mark.integration
async def test_multi_turn_persistence_and_conversation_isolation(tmp_path: Path) -> None:
    model = ScriptedCodeModel()
    async with LocalRuntime(repl_settings(tmp_path), model=model) as runtime:
        init_code = (
            "import math\nSCALE = 7\ndef combine(n):\n    return int(math.sqrt(n)) * SCALE\n"
            "combine(9)"
        )
        assert "21" in await run_snippet(runtime, model, "thread-a", init_code)
        assert "40" in await run_snippet(runtime, model, "thread-a", "SCALE += 3\ncombine(16)")
        out3 = await run_snippet(
            runtime, model, "thread-a", "import json\njson.dumps({'v': combine(25), 's': SCALE})"
        )
        assert '"v": 50' in out3
        assert '"s": 10' in out3
        assert_undefined(await run_snippet(runtime, model, "thread-b", "SCALE"), "SCALE")
        assert "999" in await run_snippet(runtime, model, "thread-b", "SCALE = 999\nSCALE")
        assert "10" in await run_snippet(runtime, model, "thread-a", "SCALE")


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
    assert_undefined(results[1], "secret_val")


@pytest.mark.integration
async def test_external_writer_and_abandoned_recovery_invalidate_local_repl(
    tmp_path: Path,
) -> None:
    settings = repl_settings(tmp_path)
    model_a = ScriptedCodeModel()
    model_b = ScriptedCodeModel()

    async with (
        LocalRuntime(settings, model=model_a) as runtime_a,
        LocalRuntime(settings, model=model_b) as runtime_b,
    ):
        assert "77" in await run_snippet(runtime_a, model_a, "shared-t", "token = 77\ntoken")
        assert runtime_a._bindings.tools.repl_store.has_state("shared-t")

        assert_undefined(await run_snippet(runtime_b, model_b, "shared-t", "token"), "token")

        assert_undefined(await run_snippet(runtime_a, model_a, "shared-t", "token"), "token")
        assert "88" in await run_snippet(runtime_a, model_a, "shared-t", "token = 88\ntoken")
        assert "88" in await run_snippet(runtime_a, model_a, "shared-t", "token")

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
        assert_undefined(await run_snippet(runtime_a, model_a, "shared-t", "token"), "token")

        assert "99" in await run_snippet(runtime_a, model_a, "shared-t", "token = 99\ntoken")
        pending_claim = await runtime_a._writers.claim(
            "shared-t", instance_id=runtime_a._instance_id, kind="turn"
        )
        await runtime_a._writers.mark_pending_recovery(pending_claim.permit, kind="turn")
        await runtime_a._writers.release(pending_claim.permit, clear_pending=False)
        assert_undefined(await run_snippet(runtime_a, model_a, "shared-t", "token"), "token")


@pytest.mark.integration
async def test_local_panel_write_preserves_repl_state(tmp_path: Path) -> None:
    model = ScriptedCodeModel()
    settings = repl_settings(tmp_path, plugins=("plan",))
    async with LocalRuntime(settings, model=model) as runtime:
        assert "55" in await run_snippet(runtime, model, "panel-t", "kept = 55\nkept")
        await runtime.catalog.session_panel("plan", "panel-t", "clear")
        assert runtime._bindings.tools.repl_store.has_state("panel-t")
        assert "55" in await run_snippet(runtime, model, "panel-t", "kept")


def _last_code_return(messages: list[ModelMessage]) -> str | None:
    for msg in reversed(messages):
        for part in reversed(msg.parts):
            if isinstance(part, ToolReturnPart) and part.tool_name == "run_code":
                return str(part.content)
    return None


class _SubagentReplModel(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=self.stream,
            profile=ModelProfile(context_window=200_000),
        )
        self.parent_actions: list[tuple[str, dict[str, object]]] = []
        self.child_snippets: list[str | tuple[str, bool]] = []
        self.child_ids: list[str] = []
        self.child_outputs: list[str] = []
        self.top_outputs: list[str] = []
        self.child_before_code: asyncio.Event | None = None
        self.child_release_before_code: asyncio.Event | None = None
        self.child_after_code: asyncio.Event | None = None
        self.child_hold: asyncio.Event | None = None

    async def stream(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        child_id = DelegationTasks.child_id()
        if child_id is not None:
            async for chunk in self._stream_child(child_id, messages):
                yield chunk
            return
        async for chunk in self._stream_parent(messages, info):
            yield chunk

    async def _stream_child(
        self, child_id: str, messages: list[ModelMessage]
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if child_id not in self.child_ids:
            self.child_ids.append(child_id)
        last = _last_code_return(messages)
        if (
            last is not None
            and len(messages) > 1
            and any(
                isinstance(part, ToolReturnPart) and part.tool_name == "run_code"
                for part in messages[-1].parts
            )
        ):
            self.child_outputs.append(last)
            if self.child_after_code is not None:
                self.child_after_code.set()
            if self.child_hold is not None:
                await self.child_hold.wait()
            yield "child done"
            return
        if self.child_snippets:
            if self.child_before_code is not None:
                self.child_before_code.set()
            if self.child_release_before_code is not None:
                await self.child_release_before_code.wait()
            entry = self.child_snippets.pop(0)
            code, restart = entry if isinstance(entry, tuple) else (entry, False)
            payload = {"code": code, **({"restart": True} if restart else {})}
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps(payload))}
            return
        yield "child done"

    async def _stream_parent(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if any(
            isinstance(part, ToolReturnPart) and part.tool_name == "run_code"
            for part in messages[-1].parts
        ):
            last = _last_code_return(messages)
            if last is not None:
                self.top_outputs.append(last)
        if self.parent_actions:
            name, args = self.parent_actions[0]
            if name == "delegate_task" and "delegate_task" not in {
                t.name for t in info.function_tools
            }:
                yield {
                    0: DeltaToolCall(
                        name="load_capability", json_args=json.dumps({"id": "sub_agents"})
                    )
                }
                return
            self.parent_actions.pop(0)
            yield {0: DeltaToolCall(name=name, json_args=json.dumps(args))}
            return
        yield "done"


async def _run_subagent_turn(runtime: LocalRuntime, thread: str, prompt: str) -> None:
    events = [ev async for ev in runtime.run_stream(RunRequest(thread_id=thread, prompt=prompt))]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]


@pytest.mark.integration
async def test_delete_thread_with_running_background_child_purges_repl_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "global"))
    model = _SubagentReplModel()
    model.child_after_code = asyncio.Event()
    model.child_hold = asyncio.Event()
    model.parent_actions.append(
        ("delegate_task", {"agent_name": "self", "task": "run in bg", "background": True})
    )
    model.child_snippets.append("bg_secret = 42\nbg_secret")

    async with LocalRuntime(
        repl_settings(tmp_path, plugins=("subagents",)), model=model
    ) as runtime:
        await _run_subagent_turn(runtime, "bg-parent", "launch background child")
        await asyncio.wait_for(model.child_after_code.wait(), 5)
        extension = runtime._bindings.extensions["subagents"]
        assert isinstance(extension, DelegationSession)
        owner = await extension.tasks()
        assert len(model.child_ids) == 1
        child_id = model.child_ids[0]
        assert owner.records[child_id].status == "running"
        assert "42" in model.child_outputs[0]

        assert await runtime.catalog.delete_session("bg-parent")
        assert len(runtime._bindings.tools.repl_store) == 0
        assert not owner.records


@pytest.mark.integration
async def test_delegated_child_and_top_level_thread_with_same_id_stay_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "global"))
    model = _SubagentReplModel()
    model.parent_actions.append(("delegate_task", {"agent_name": "self", "task": "set secret"}))
    model.child_snippets.append("child_secret = 'from-child'\nchild_secret")

    async with LocalRuntime(
        repl_settings(tmp_path, plugins=("subagents",)), model=model
    ) as runtime:
        await _run_subagent_turn(runtime, "parent-ns", "delegate first")
        assert len(model.child_ids) == 1
        child_id = model.child_ids[0]
        assert "from-child" in model.child_outputs[0]
        store = runtime._bindings.tools.repl_store
        assert len(store) == 1
        assert not store.has_state(child_id)

        model.parent_actions.append(("run_code", {"code": "child_secret"}))
        await _run_subagent_turn(runtime, child_id, "probe child secret")
        assert_undefined(model.top_outputs[-1], "child_secret")

        model.parent_actions.append(("run_code", {"code": "top_val = 777\ntop_val"}))
        await _run_subagent_turn(runtime, child_id, "set own value")
        assert "777" in model.top_outputs[-1]
        assert store.has_state(child_id)

        model.parent_actions.append(
            ("delegate_task", {"agent_name": "self", "task": "check secret", "resume": child_id})
        )
        model.child_snippets.append("child_secret")
        await _run_subagent_turn(runtime, "parent-ns", "resume child")
        assert "from-child" in model.child_outputs[-1]
        assert len(store) == 2

        assert await runtime.catalog.delete_session("parent-ns")
        assert store.has_state(child_id)
        assert len(store) == 1

        model.parent_actions.append(("run_code", {"code": "top_val"}))
        await _run_subagent_turn(runtime, child_id, "read own value after parent delete")
        assert "777" in model.top_outputs[-1]


async def _resume_child_snippet(
    runtime: LocalRuntime,
    model: _SubagentReplModel,
    thread: str,
    child_id: str,
    snippet: str | tuple[str, bool],
) -> str:
    model.parent_actions.append(
        ("delegate_task", {"agent_name": "self", "task": "resume child", "resume": child_id})
    )
    model.child_snippets.append(snippet)
    await _run_subagent_turn(runtime, thread, "resume child")
    return model.child_outputs[-1]


@pytest.mark.integration
async def test_late_background_child_save_fenced_after_external_writer_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "global"))
    shared_store = InMemoryStepStore()
    model_a = _SubagentReplModel()
    model_b = ScriptedCodeModel()

    async with (
        LocalRuntime(
            repl_settings(tmp_path, plugins=("subagents",)), model=model_a, step_store=shared_store
        ) as runtime_a,
        LocalRuntime(repl_settings(tmp_path), model=model_b, step_store=shared_store) as runtime_b,
    ):
        model_a.child_after_code = asyncio.Event()
        model_a.child_hold = asyncio.Event()
        model_a.parent_actions.append(
            ("delegate_task", {"agent_name": "self", "task": "set old value", "background": True})
        )
        model_a.child_snippets.append("old_value = 199\nold_value")
        await _run_subagent_turn(runtime_a, "shared-bg", "gen 1 launch bg child")
        await asyncio.wait_for(model_a.child_after_code.wait(), 5)
        assert "199" in model_a.child_outputs[-1]
        child_id = model_a.child_ids[-1]

        assert "2" in await run_snippet(runtime_b, model_b, "shared-bg", "1 + 1")
        await _run_subagent_turn(runtime_a, "shared-bg", "gen 3 triggers discard")

        extension = runtime_a._bindings.extensions["subagents"]
        assert isinstance(extension, DelegationSession)
        owner = await extension.tasks()
        model_a.child_hold.set()
        await asyncio.wait_for(owner.wait_children(None), 5)
        assert len(runtime_a._bindings.tools.repl_store) == 0

        model_a.child_after_code = model_a.child_hold = None
        assert_undefined(
            await _resume_child_snippet(runtime_a, model_a, "shared-bg", child_id, "old_value"),
            "old_value",
        )
        assert "202" in await _resume_child_snippet(
            runtime_a, model_a, "shared-bg", child_id, "fresh_value = 202\nfresh_value"
        )
        assert "202" in await _resume_child_snippet(
            runtime_a, model_a, "shared-bg", child_id, "fresh_value"
        )

        model_a.child_after_code = asyncio.Event()
        model_a.child_hold = asyncio.Event()
        model_a.parent_actions.append(
            ("delegate_task", {"agent_name": "self", "task": "control bg", "background": True})
        )
        model_a.child_snippets.append("kept_value = 303\nkept_value")
        await _run_subagent_turn(runtime_a, "control-bg", "control gen 1 launch bg")
        await asyncio.wait_for(model_a.child_after_code.wait(), 5)
        control_child_id = model_a.child_ids[-1]

        await _run_subagent_turn(runtime_a, "control-bg", "control gen 2 consecutive local turn")
        model_a.child_hold.set()
        await asyncio.wait_for(owner.wait_children(None), 5)

        model_a.child_after_code = model_a.child_hold = None
        assert "303" in await _resume_child_snippet(
            runtime_a, model_a, "control-bg", control_child_id, "kept_value"
        )


@pytest.mark.integration
async def test_late_background_child_restart_and_pre_code_discard_are_fenced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "global"))
    shared_store = InMemoryStepStore()
    model_a = _SubagentReplModel()
    model_b = ScriptedCodeModel()

    async with (
        LocalRuntime(
            repl_settings(tmp_path, plugins=("subagents",)), model=model_a, step_store=shared_store
        ) as runtime_a,
        LocalRuntime(repl_settings(tmp_path), model=model_b, step_store=shared_store) as runtime_b,
    ):
        model_a.child_before_code = asyncio.Event()
        model_a.child_release_before_code = asyncio.Event()
        model_a.parent_actions.append(
            ("delegate_task", {"agent_name": "self", "task": "restart bg", "background": True})
        )
        model_a.child_snippets.append(("restarted_val = 404\nrestarted_val", True))
        await _run_subagent_turn(runtime_a, "shared-bg-restart", "launch restart bg child")
        await asyncio.wait_for(model_a.child_before_code.wait(), 5)
        restart_child_id = model_a.child_ids[-1]

        assert "3" in await run_snippet(runtime_b, model_b, "shared-bg-restart", "1 + 2")
        await _run_subagent_turn(runtime_a, "shared-bg-restart", "discard before first run_code")

        extension = runtime_a._bindings.extensions["subagents"]
        assert isinstance(extension, DelegationSession)
        owner = await extension.tasks()
        model_a.child_release_before_code.set()
        await asyncio.wait_for(owner.wait_children(None), 5)
        assert len(runtime_a._bindings.tools.repl_store) == 0

        model_a.child_before_code = model_a.child_release_before_code = None
        assert_undefined(
            await _resume_child_snippet(
                runtime_a, model_a, "shared-bg-restart", restart_child_id, "restarted_val"
            ),
            "restarted_val",
        )


@pytest.mark.integration
async def test_unrelated_discards_during_active_restart_turn_do_not_reverse_restart(
    tmp_path: Path,
) -> None:
    model = ScriptedCodeModel()
    async with LocalRuntime(repl_settings(tmp_path), model=model) as runtime:
        assert "111" in await run_snippet(runtime, model, "t-restart", "old_var = 111\nold_var")

        model.after_tool_return = asyncio.Event()
        model.resume_after_return = asyncio.Event()
        turn_task = asyncio.create_task(
            run_snippet(runtime, model, "t-restart", "new_var = 222\nnew_var", restart=True)
        )
        await asyncio.wait_for(model.after_tool_return.wait(), 5)
        for idx in range(300):
            runtime._bindings.tools.repl_store.discard(f"unrelated-thread-{idx}")
        model.resume_after_return.set()
        assert "222" in await turn_task

        model.after_tool_return = model.resume_after_return = None
        assert "222" in await run_snippet(runtime, model, "t-restart", "new_var")
        assert_undefined(await run_snippet(runtime, model, "t-restart", "old_var"), "old_var")


@pytest.mark.integration
async def test_empty_thread_id_delegated_child_skips_repl_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "global"))
    model = _SubagentReplModel()
    model.parent_actions.append(
        ("delegate_task", {"agent_name": "self", "task": "run code from empty thread"})
    )
    model.child_snippets.append("anon_secret = 999\nanon_secret")

    async with LocalRuntime(
        repl_settings(tmp_path, plugins=("subagents",)), model=model
    ) as runtime:
        await _run_subagent_turn(runtime, "", "delegate from empty thread id")
        assert len(model.child_ids) == 1
        assert "999" in model.child_outputs[0]
        extension = runtime._bindings.extensions["subagents"]
        assert isinstance(extension, DelegationSession)
        owner = await extension.tasks()
        assert owner.records[model.child_ids[0]].conversation_id != ""
        assert len(runtime._bindings.tools.repl_store) == 0


@pytest.mark.integration
async def test_background_child_entering_wrap_run_after_discard_inherits_parent_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "global"))
    shared_store = InMemoryStepStore()
    model_a = _SubagentReplModel()
    model_b = ScriptedCodeModel()

    async with (
        LocalRuntime(
            repl_settings(tmp_path, plugins=("subagents",)), model=model_a, step_store=shared_store
        ) as runtime_a,
        LocalRuntime(repl_settings(tmp_path), model=model_b, step_store=shared_store) as runtime_b,
    ):
        orig_wrap_run = runtime_a._bindings.tools.wrap_run
        child_entering = asyncio.Event()
        allow_child_enter = asyncio.Event()
        gate_first_child = True

        async def _gated_wrap_run(ctx, *, handler):
            nonlocal gate_first_child
            if gate_first_child and DelegationTasks.child_id() is not None:
                gate_first_child = False
                child_entering.set()
                await allow_child_enter.wait()
            return await orig_wrap_run(ctx, handler=handler)

        monkeypatch.setattr(runtime_a._bindings.tools, "wrap_run", _gated_wrap_run)
        model_a.parent_actions.append(
            ("delegate_task", {"agent_name": "self", "task": "pre-wrap bg", "background": True})
        )
        model_a.child_snippets.append("pre_wrap_val = 505\npre_wrap_val")
        await _run_subagent_turn(runtime_a, "shared-bg-pre-wrap", "launch bg before wrap")
        await asyncio.wait_for(child_entering.wait(), 5)

        assert "5" in await run_snippet(runtime_b, model_b, "shared-bg-pre-wrap", "2 + 3")
        await _run_subagent_turn(runtime_a, "shared-bg-pre-wrap", "discard before child wrap_run")

        extension = runtime_a._bindings.extensions["subagents"]
        assert isinstance(extension, DelegationSession)
        owner = await extension.tasks()
        allow_child_enter.set()
        await asyncio.wait_for(owner.wait_children(None), 5)
        assert len(model_a.child_ids) == 1
        assert "505" in model_a.child_outputs[-1]
        assert len(runtime_a._bindings.tools.repl_store) == 0

        assert_undefined(
            await _resume_child_snippet(
                runtime_a, model_a, "shared-bg-pre-wrap", model_a.child_ids[0], "pre_wrap_val"
            ),
            "pre_wrap_val",
        )
