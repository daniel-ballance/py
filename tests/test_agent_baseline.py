"""Contract checks against actual Pydantic AI requests, tools and history."""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import ActivitySnapshotEvent, EventType
from pydantic_ai import ModelMessage, ModelResponse
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.messages import (
    BinaryContent,
    CompactionPart,
    ModelRequest,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai_harness import CodeMode, ToolOutputLimits
from pydantic_ai_harness.compaction import compact_now
from pydantic_ai_harness.step_persistence import InMemoryStepStore

from py_agent.config import PySettings
from py_agent.config.paths import workspace_state_dir
from py_agent.core.agent import build_capabilities, build_compaction_capability
from py_agent.core.agent.native_history import restore_history
from py_agent.core.agent.preview import first_prompt
from py_agent.core.session import LocalRuntime
from py_agent.core.session.store import create_step_store, load_thread_history
from py_agent.protocol import RunRequest


def test_session_preview_excludes_images_shell_output_and_file_contents() -> None:
    image = BinaryContent(data=b"abc", media_type="image/png")
    shell = "[User shell command on the TUI client]\n$ ls\nresult\n(exit code: 0)\n\n"
    prompt = shell + '  Fix   @a.py\n  please\n\n<referenced_file path="a.py">\nprivate'
    message = ModelRequest(parts=[UserPromptPart(content=[image, prompt])])
    assert first_prompt([message]) == "Fix @a.py please"
    assert first_prompt([ModelRequest(parts=[UserPromptPart(content=[image, " "])])]) is None
    assert first_prompt([ModelRequest(parts=[UserPromptPart(content="x" * 400)])]) == "x" * 160


def test_baseline_and_opt_ins(tmp_path: Path) -> None:
    settings = PySettings(
        workspace=tmp_path,
        no_plugins=True,
        speculative_tools=("shell", "write_file", "read_file", "grep"),
    )
    caps = build_capabilities(settings)
    mode = next(c for c in caps if isinstance(c, CodeMode))
    assert not mode.eager
    assert mode.speculate == ("read_file", "grep")

    def _capability_names(items: list[AbstractCapability[None]]) -> set[str]:
        found: set[str] = set()
        for cap in items:
            cur: AbstractCapability[None] = cap
            while isinstance(cur, WrapperCapability):
                found.add(type(cur).__name__)
                cur = cur.wrapped
            found.add(type(cur).__name__)
            if isinstance(cur, ToolOutputLimits):
                found.add("ToolOutputLimits")
        return found

    names = _capability_names(caps)
    assert {
        "CodeMode",
        "DetectLoops",
        "ToolOutputLimits",
        "WrapUpAtLimits",
        "ReportStaleFiles",
        "LabelCrossModelHistory",
    } <= names
    assert not names & {
        "Skills",
        "Planning",
        "RepairToolArguments",
        "DeduplicateFileReads",
        "SubAgents",
    }
    configured = PySettings(
        workspace=tmp_path,
        enabled_plugins=("skills", "eager", "plan", "web", "repair_tool_arguments"),
    )
    caps = build_capabilities(configured)
    assert next(c for c in caps if isinstance(c, CodeMode)).eager
    assert {
        "Skills",
        "Planning",
        "WebSearch",
        "WebFetch",
        "Citations",
        "RepairToolArguments",
    } <= _capability_names(caps)


@pytest.mark.parametrize("plugins", [(), ("eager",)])
async def test_code_mode_limits_only_the_outer_result(
    tmp_path: Path, plugins: tuple[str, ...]
) -> None:
    (tmp_path / "large.txt").write_text(("x" * 100 + "\n") * 320)
    results: list[str] = []

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        assert [t.name for t in info.function_tools] == ["run_code"]
        if len(messages) == 1:
            code = "print((await read_file(path='large.txt')).count('x' * 100) * 100)"
        else:
            part = messages[-1].parts[0]
            assert isinstance(part, ToolReturnPart)
            results.append(part.model_response_str())
            if len(results) == 1:
                code = "'q' * 63_999"
            elif len(results) == 2:
                code = "'q' * 64_000"
            elif len(results) == 3:
                assert isinstance(part.metadata, dict)
                handle = part.metadata["overflow_handle"]
                code = f"await read_file(path={handle!r})"
            else:
                yield "ok"
                return
        yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}

    settings = PySettings(workspace=tmp_path, enabled_plugins=plugins)
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        assert not runtime.list_skills()
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="test", prompt="go"))]
        info = runtime.session_info("test")
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]
    assert info.tool_names == ["run_code"]
    assert set(info.nested_tool_names) == {*settings.filesystem_tools, "shell"}
    assert "32000" in results[0]
    assert results[1] == "q" * 63_999
    assert "Read it with read_file(path=" in results[2]
    assert "read_tool_result" not in results[2]
    assert len(results[2]) < 64_000
    assert "line 1 is 64,000 chars" in results[3]
    assert not (tmp_path / ".pydantic-ai-harness").exists()
    assert str(workspace_state_dir(tmp_path)) in results[2]


def test_spill_readers_remain_without_file_access(tmp_path):
    settings = PySettings(workspace=tmp_path, filesystem_tools=("list_files",))
    caps = build_capabilities(settings)
    limits = next(c for c in caps if isinstance(c, ToolOutputLimits))
    assert limits.get_toolset() is not None


async def test_repair_run_code_envelope(tmp_path: Path) -> None:
    results = []

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="run_code", json_args='{"code": "print(42)",}')}
        else:
            results.append(messages[-1].parts[0])
            yield "ok"

    settings = PySettings(workspace=tmp_path, enabled_plugins=("repair_tool_arguments",))
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="test", prompt="go"))]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]
    assert results[0].part_kind == "tool-return"
    assert "42" in str(results[0])


async def _stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "reply"


class _NativeModel(FunctionModel):
    def __init__(self, window: int = 200000) -> None:
        super().__init__(
            stream_function=_stream,
            profile=ModelProfile(
                context_window=window,
                supports_compaction_on_demand=True,
                compaction_instructions="replaces_prompt",
            ),
        )
        self.focuses: list[str | None] = []

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        assert request_context.messages
        self.focuses.append(instructions)
        return ModelResponse(
            parts=[CompactionPart(provider_name=self.system, encrypted_content="native-only")],
            provider_name=self.system,
        )


class _OtherModel(FunctionModel):
    @property
    def system(self) -> str:
        return "other"


async def test_native_compaction_focus_and_fork_across_providers(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, no_plugins=True)
    store = create_step_store(settings)
    model = _NativeModel()
    async with LocalRuntime(settings, model=model, step_store=store) as runtime:
        for prompt in ("first", "second"):
            events = [
                ev
                async for ev in runtime.run_stream(RunRequest(thread_id="original", prompt=prompt))
            ]
            assert events[-1].type == EventType.RUN_FINISHED, events[-1]
        summary = await runtime.compact_session("original", focus="retain tests")
        assert summary.compacted
        assert model.focuses == ["retain tests"]
        assert len(await runtime.list_sessions()) == 1
        fork = await runtime.fork_session("original")
        history = await load_thread_history(store, fork.thread_id)
        assert history is not None
        assert "native-only" in str(history)
        assert await restore_history(store, history, model) is history
        foreign = _OtherModel(stream_function=_stream)
        expanded = await restore_history(store, history, foreign)
        assert "native-only" not in str(expanded)
        assert "first" in str(expanded)
        assert "second" in str(expanded)


async def test_compaction_boundaries_and_portable_summary() -> None:
    store = InMemoryStepStore()
    history: list[ModelMessage] = []
    for turn in range(14):
        history.extend(
            [
                ModelRequest(parts=[UserPromptPart(str(turn))]),
                ModelResponse(parts=[TextPart("answer " * 80)]),
            ]
        )
    seen = []

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(str(messages))
        return ModelResponse(parts=[TextPart("Summary across providers")])

    model = FunctionModel(summarize)
    strategy = build_compaction_capability(store)
    assert await compact_now(strategy, history[:2], model=model) == history[:2]
    compacted = await compact_now(strategy, history, model=model, focus="keep decisions")
    assert "keep decisions" in str(seen)
    assert "Summary across providers" in str(compacted)
    assert len(compacted) < len(history)
    assert await restore_history(store, compacted, model) == compacted


async def test_automatic_threshold_compacts_with_active_model(tmp_path: Path) -> None:
    model = _NativeModel(window=8000)
    settings = PySettings(workspace=tmp_path, no_plugins=True)
    async with LocalRuntime(settings, model=model) as runtime:
        for prompt in ("remember the first turn", "large input " * 3500):
            events = [
                e async for e in runtime.run_stream(RunRequest(thread_id="same", prompt=prompt))
            ]
            assert events[-1].type == EventType.RUN_FINISHED, events[-1]
        activities = [
            e.content
            for e in events
            if isinstance(e, ActivitySnapshotEvent) and e.activity_type == "py.compaction"
        ]
        assert model.focuses == [None]
        assert activities == [{"status": "started"}, {"status": "finished", "handler": "native"}]


async def test_provider_switch_replays_history_in_runtime(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, no_plugins=True)
    seen = []

    async def inspect_history(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(str(messages))
        yield "ok"

    async with LocalRuntime(settings, model=_NativeModel()) as original:
        async for _ in original.run_stream(RunRequest(thread_id="switch", prompt="specific input")):
            pass
        assert (await original.compact_session("switch")).compacted
    async with LocalRuntime(
        settings, model=_OtherModel(stream_function=inspect_history)
    ) as resumed:
        events = [
            e async for e in resumed.run_stream(RunRequest(thread_id="switch", prompt="more"))
        ]
        assert events[-1].type == EventType.RUN_FINISHED, events[-1]
        assert "specific input" in seen[0]
        assert "native-only" not in seen[0]


async def test_clear_threshold_never_spends_a_summary_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _NativeModel(window=10000)
    settings = PySettings(workspace=tmp_path, no_plugins=True)
    monkeypatch.setattr(
        "py_agent.core.agent.context.estimate_context_tokens", lambda *_a, **_kw: 7500
    )
    async with LocalRuntime(settings, model=model) as runtime:
        for prompt in ("hello", "follow up"):
            events = [
                ev async for ev in runtime.run_stream(RunRequest(thread_id="thread", prompt=prompt))
            ]
            assert events[-1].type == EventType.RUN_FINISHED, events[-1]
        assert any(
            isinstance(event, ActivitySnapshotEvent) and event.activity_type == "py.compaction"
            for event in events
        )
        assert model.focuses == []
