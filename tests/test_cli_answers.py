"""Deterministic CLI tests for provisional answer buffering, streaming, and redirects."""

import asyncio
import io
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from ag_ui.core import CustomEvent, TextMessageStartEvent
from pydantic_ai import CallToolsNode, ModelRetry, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai_harness.refine_output import RefineOutput
from pydantic_ai_harness.require_verification import RequireVerification
from pydantic_graph import End

from py_agent.config import PySettings
from py_agent.core.agent.answer_policy import AnswerPolicyCapability
from py_agent.core.agent.builder import build_capabilities
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.cli import run_headless
from py_agent.plugins import PluginContext, PluginRegistry, PyPlugin
from py_agent.protocol import EVENT_ANSWER, PROVISIONAL_TEXT_KEY, RunRequest


class _RecordingStream(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.flushes: list[str] = []

    def flush(self) -> None:
        super().flush()
        self.flushes.append(self.getvalue())


class _CapPlugin(PyPlugin):
    def __init__(self, factory: Callable[[], AbstractCapability[None]]) -> None:
        self.name = "cap"
        self.description = "Test capability plugin."
        self._factory = factory

    def agent_capability(self, ctx: PluginContext) -> AbstractCapability[None]:
        _ = ctx
        return self._factory()


def _registry(factory: Callable[[], AbstractCapability[None]]) -> PluginRegistry:
    registry = PluginRegistry()
    registry.register(_CapPlugin(factory))
    return registry


def _code(script: str) -> dict[int, DeltaToolCall]:
    return {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": script}))}


def _runtime(
    tmp_path: Path,
    stream_fn: Callable[
        [list[ModelMessage], AgentInfo], AsyncIterator[str | dict[int, DeltaToolCall]]
    ],
    *,
    plugins: PluginRegistry | None = None,
) -> LocalRuntime:
    settings = PySettings(
        workspace=tmp_path, enabled_plugins=(), session_db=tmp_path / ".py" / "sessions.db"
    )
    return LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn), plugins=plugins)


_MATRIX_STEPS: dict[str, tuple[str, ...]] = {
    "list_files": ("await list_files()",),
    "write_only": ("await write_file(path='a.py', content='X = 1\\n')",),
    "write_then_pytest": (
        "await write_file(path='a.py', content='X = 1\\n')",
        "await shell(command='pytest -q')",
    ),
    "write_pytest_write": (
        "await write_file(path='a.py', content='X = 1\\n')",
        "await shell(command='pytest -q')",
        "await write_file(path='a.py', content='X = 2\\n')",
    ),
}


@pytest.mark.parametrize(
    ("case", "expected_requests", "expected_stdout"),
    [
        ("list_files", 2, "candidate 2\n"),
        ("write_only", 3, "candidate 3\n"),
        ("write_then_pytest", 3, "candidate 3\n"),
        ("write_pytest_write", 5, "candidate 5\n"),
    ],
)
async def test_verification_reproduction_matrix(
    tmp_path: Path, case: str, expected_requests: int, expected_stdout: str
) -> None:
    (tmp_path / "test_ok.py").write_text("def test_pass():\n    assert True\n", encoding="utf-8")
    steps = _MATRIX_STEPS[case]
    count = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal count
        _ = messages, info
        count += 1
        if count <= len(steps):
            yield _code(steps[count - 1])
            return
        yield f"candidate {count}"

    out, err = io.StringIO(), io.StringIO()
    runtime = _runtime(
        tmp_path, stream_fn, plugins=_registry(lambda: RequireVerification(max_attempts=1))
    )
    code = await run_headless(
        runtime, RunRequest(thread_id=f"case-{case}", prompt="Run"), stdout=out, stderr=err
    )
    assert code == 0
    assert count == expected_requests
    assert out.getvalue() == expected_stdout
    assert err.getvalue() == ""


@pytest.mark.parametrize(
    ("scenario", "expect_live_flush", "expected_stdout"),
    [
        ("default_after_write", True, "hello world\n"),
        ("rv_after_list", True, "hello world\n"),
        ("rv_after_pytest", True, "hello world\n"),
        ("rv_zero_attempts", True, "hello world\n"),
        ("rv_unverified_write", False, "candidate 3\n"),
    ],
)
async def test_streaming_barrier_flushes_safe_and_buffers_provisional(
    tmp_path: Path, scenario: str, *, expect_live_flush: bool, expected_stdout: str
) -> None:
    (tmp_path / "test_ok.py").write_text("def test_pass():\n    assert True\n", encoding="utf-8")
    first_sent, release = asyncio.Event(), asyncio.Event()
    count = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal count
        _ = messages, info
        count += 1
        if count == 1:
            cmd = (
                "await list_files()"
                if scenario == "rv_after_list"
                else "await write_file(path='a.py', content='X = 1\\n')"
            )
            yield _code(cmd)
            return
        if scenario == "rv_after_pytest" and count == 2:
            yield _code("await shell(command='pytest -q')")
            return
        if count == (3 if scenario == "rv_after_pytest" else 2):
            yield "hello "
            first_sent.set()
            await release.wait()
            yield "world"
            return
        yield f"candidate {count}"

    plugins: PluginRegistry | None = None
    if scenario == "rv_zero_attempts":
        plugins = _registry(lambda: RequireVerification(max_attempts=0))
    elif scenario != "default_after_write":
        plugins = _registry(lambda: RequireVerification(max_attempts=1))

    out, err = _RecordingStream(), io.StringIO()
    task = asyncio.create_task(
        run_headless(
            _runtime(tmp_path, stream_fn, plugins=plugins),
            RunRequest(thread_id=f"barrier-{scenario}", prompt="Go"),
            stdout=out,
            stderr=err,
        )
    )
    await asyncio.wait_for(first_sent.wait(), timeout=5)
    await asyncio.sleep(0.05)
    assert (
        (out.getvalue() == "hello " and "hello " in out.flushes)
        if expect_live_flush
        else (out.getvalue() == "" and out.flushes == [])
    )
    release.set()
    assert await asyncio.wait_for(task, timeout=10) == 0
    assert out.getvalue() == expected_stdout
    assert err.getvalue() == ""


async def test_multi_attempt_verification_and_tool_narration(tmp_path: Path) -> None:
    count = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal count
        _ = messages, info
        count += 1
        if count == 1:
            yield _code("await write_file(path='a.py', content='X = 1\\n')")
            return
        if count == 2:
            yield "Checking files. "
            yield _code("await list_files()")
            return
        if count == 4:
            yield _code("await list_files()")
            return
        yield f"candidate {count}"

    out, err = io.StringIO(), io.StringIO()
    runtime = _runtime(
        tmp_path, stream_fn, plugins=_registry(lambda: RequireVerification(max_attempts=2))
    )
    code = await run_headless(
        runtime, RunRequest(thread_id="multi-attempt", prompt="Edit"), stdout=out, stderr=err
    )
    assert code == 0
    assert count == 6
    assert out.getvalue() == "Checking files. candidate 6\n"
    assert err.getvalue() == ""


async def test_refine_output_and_wrapper_capability(tmp_path: Path) -> None:
    count = 0

    async def refine_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal count
        _ = messages, info
        count += 1
        yield f"draft {count}"

    out = io.StringIO()
    code = await run_headless(
        _runtime(tmp_path, refine_stream, plugins=_registry(lambda: RefineOutput(rounds=2))),
        RunRequest(thread_id="refine", prompt="Draft"),
        stdout=out,
    )
    assert code == 0
    assert count == 3
    assert out.getvalue() == "draft 3\n"

    wrap_count = 0

    async def wrap_stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal wrap_count
        _ = messages, info
        wrap_count += 1
        if wrap_count == 1:
            yield _code("await write_file(path='w.py', content='Y = 1\\n')")
            return
        yield f"wrapped {wrap_count}"

    wrapped_out = io.StringIO()
    wrapped_reg = _registry(lambda: WrapperCapability(wrapped=RequireVerification(max_attempts=1)))
    code = await run_headless(
        _runtime(tmp_path, wrap_stream, plugins=wrapped_reg),
        RunRequest(thread_id="wrapped", prompt="Wrap"),
        stdout=wrapped_out,
    )
    assert code == 0
    assert wrap_count == 3
    assert wrapped_out.getvalue() == "wrapped 3\n"


async def test_custom_after_node_run_and_rejected_model_response(tmp_path: Path) -> None:
    @dataclass
    class _RedirectOnce(AbstractCapability[None]):
        redirected: bool = False

        async def after_node_run(
            self, ctx: RunContext[None], *, node: AgentNode[None], result: NodeResult[None]
        ) -> NodeResult[None]:
            if not self.redirected and isinstance(node, CallToolsNode) and isinstance(result, End):
                self.redirected = True
                ctx.enqueue("Try again", priority="when_idle")
            return result

    @dataclass
    class _RejectOnce(AbstractCapability[None]):
        rejected: bool = False

        async def after_model_request(
            self,
            ctx: RunContext[None],
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            _ = ctx, request_context
            if not self.rejected:
                self.rejected = True
                reason = "retry"
                raise ModelRetry(reason)
            return response

    count = 0

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        nonlocal count
        _ = messages, info
        count += 1
        yield f"attempt {count}"

    for tid, factory in (("custom-redirect", _RedirectOnce), ("custom-reject", _RejectOnce)):
        count = 0
        out = io.StringIO()
        code = await run_headless(
            _runtime(tmp_path, stream_fn, plugins=_registry(factory)),
            RunRequest(thread_id=tid, prompt="Go"),
            stdout=out,
        )
        assert code == 0
        assert out.getvalue() == "attempt 2\n"


async def test_default_py_emits_no_answer_policy_or_markers(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "sessions.db")
    assert not any(isinstance(cap, AnswerPolicyCapability) for cap in build_capabilities(settings))

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = messages, info
        yield "plain answer"

    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn)) as runtime:
        events = [
            event
            async for event in runtime.run_stream(RunRequest(thread_id="default-py", prompt="Hi"))
        ]
    assert not any(isinstance(ev, CustomEvent) and ev.name == EVENT_ANSWER for ev in events)
    assert not any(
        isinstance(ev, TextMessageStartEvent)
        and isinstance(ev.metadata, dict)
        and PROVISIONAL_TEXT_KEY in ev.metadata
        for ev in events
    )
