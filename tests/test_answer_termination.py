"""Termination, cancellation, request-limit, and edge-case tests for provisional answers."""

import asyncio
import io
import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest
from ag_ui.core import (
    CustomEvent,
    RunErrorEvent,
    RunFinishedCancelledOutcome,
    RunFinishedEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai_harness.refine_output import RefineOutput
from pydantic_ai_harness.require_verification import RequireVerification

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.cli import run_headless, run_headless_stream
from py_agent.interfaces.cli.answers import PlainAnswerRenderer
from py_agent.plugins import PluginContext, PluginRegistry, PyPlugin
from py_agent.protocol import (
    EVENT_ANSWER,
    PROVISIONAL_TEXT_KEY,
    RunRequest,
    parse_answer_disposition,
)


class _CapPlugin(PyPlugin):
    def __init__(self, factory: Callable[[], AbstractCapability[None]]) -> None:
        self.name = "term-cap"
        self.description = "Termination test capability."
        self._factory = factory

    def agent_capability(self, ctx: PluginContext) -> AbstractCapability[None]:
        _ = ctx
        return self._factory()


def _registry(factory: Callable[[], AbstractCapability[None]]) -> PluginRegistry:
    registry = PluginRegistry()
    registry.register(_CapPlugin(factory))
    return registry


def _write_call() -> dict[int, DeltaToolCall]:
    return {
        0: DeltaToolCall(
            name="run_code",
            json_args=json.dumps({"code": "await write_file(path='t.py', content='V = 1\\n')"}),
        )
    }


def _runtime(
    tmp_path: Path,
    stream_fn: Callable[
        [list[ModelMessage], AgentInfo], AsyncIterator[str | dict[int, DeltaToolCall]]
    ],
    factory: Callable[[], AbstractCapability[None]],
    *,
    request_limit: int | None = None,
) -> LocalRuntime:
    settings = PySettings(
        workspace=tmp_path,
        enabled_plugins=(),
        session_db=tmp_path / ".py" / "sessions.db",
        request_limit=request_limit,
    )
    return LocalRuntime(
        settings,
        model=FunctionModel(stream_function=stream_fn),
        plugins=_registry(factory),
    )


async def test_runtime_cancel_mid_candidate_outputs_nothing(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    count = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal count
        _ = messages, info
        count += 1
        if count == 1:
            yield _write_call()
            return
        if count == 2:
            yield "provisional "
            started.set()
            await release.wait()
            yield "tail"
            return
        yield f"candidate {count}"

    out, err = io.StringIO(), io.StringIO()
    runtime = _runtime(tmp_path, stream_fn, lambda: RequireVerification(max_attempts=1))
    async with runtime:
        task = asyncio.create_task(
            run_headless_stream(
                runtime,
                RunRequest(thread_id="cancel-mid", prompt="Write"),
                stdout=out,
                stderr=err,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        runtime.cancel("cancel-mid")
        release.set()
        code = await asyncio.wait_for(task, timeout=10)
    assert code == 0
    assert out.getvalue() == ""
    assert err.getvalue() == ""


async def test_runtime_cancel_after_redirect_before_next_yield(tmp_path: Path) -> None:
    req3_entered = asyncio.Event()
    release = asyncio.Event()
    count = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal count
        _ = messages, info
        count += 1
        if count == 1:
            yield _write_call()
            return
        if count == 2:
            yield "candidate 2"
            return
        req3_entered.set()
        await release.wait()
        yield "candidate 3"

    out, err = io.StringIO(), io.StringIO()
    runtime = _runtime(tmp_path, stream_fn, lambda: RequireVerification(max_attempts=1))
    async with runtime:
        task = asyncio.create_task(
            run_headless_stream(
                runtime,
                RunRequest(thread_id="cancel-redirect", prompt="Write"),
                stdout=out,
                stderr=err,
            )
        )
        await asyncio.wait_for(req3_entered.wait(), timeout=5)
        runtime.cancel("cancel-redirect")
        release.set()
        code = await asyncio.wait_for(task, timeout=10)
    assert code == 0
    assert out.getvalue() == ""
    assert err.getvalue() == ""


async def test_task_cancelled_error_mid_candidate_propagates_without_stdout(tmp_path: Path) -> None:
    started = asyncio.Event()
    gate = asyncio.Event()
    count = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal count
        _ = messages, info
        count += 1
        if count == 1:
            yield _write_call()
            return
        yield "candidate 2"
        started.set()
        await gate.wait()

    out, err = io.StringIO(), io.StringIO()
    runtime = _runtime(tmp_path, stream_fn, lambda: RequireVerification(max_attempts=1))
    task = asyncio.create_task(
        run_headless(
            runtime,
            RunRequest(thread_id="cancel-task", prompt="Write"),
            stdout=out,
            stderr=err,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert out.getvalue() == ""
    assert err.getvalue() == ""


@pytest.mark.parametrize(
    ("request_limit", "expected_stdout"),
    [
        (2, "candidate 2\n"),
        (3, "candidate 3\n"),
    ],
)
async def test_require_verification_respects_wrap_up_at_request_limit(
    tmp_path: Path,
    request_limit: int,
    expected_stdout: str,
) -> None:
    count = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal count
        _ = messages, info
        count += 1
        if count == 1:
            yield _write_call()
            return
        yield f"candidate {count}"

    out, err = io.StringIO(), io.StringIO()
    runtime = _runtime(
        tmp_path,
        stream_fn,
        lambda: RequireVerification(max_attempts=1),
        request_limit=request_limit,
    )
    code = await run_headless(
        runtime,
        RunRequest(thread_id=f"limit-rv-{request_limit}", prompt="Edit"),
        stdout=out,
        stderr=err,
    )
    assert code == 0
    assert out.getvalue() == expected_stdout
    assert err.getvalue() == ""


@pytest.mark.parametrize("request_limit", [2, 3])
async def test_usage_limit_exceeded_while_candidate_pending_never_prints_candidate(
    tmp_path: Path,
    request_limit: int,
) -> None:
    count = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        nonlocal count
        _ = messages, info
        count += 1
        if request_limit == 3 and count == 1:
            yield _write_call()
            return
        yield f"draft {count}"

    out, err = io.StringIO(), io.StringIO()
    runtime = _runtime(
        tmp_path,
        stream_fn,
        lambda: RefineOutput(rounds=2),
        request_limit=request_limit,
    )
    code = await run_headless(
        runtime,
        RunRequest(thread_id=f"limit-refine-{request_limit}", prompt="Draft"),
        stdout=out,
        stderr=err,
    )
    assert code == 1
    assert out.getvalue() == ""
    assert "Error:" in err.getvalue()
    assert "request_limit" in err.getvalue()


def test_plain_renderer_edge_cases_and_cancelled_outcome() -> None:
    out, err = io.StringIO(), io.StringIO()
    renderer = PlainAnswerRenderer(out, err)
    renderer.handle(
        TextMessageStartEvent(
            message_id="m1", role="assistant", metadata={PROVISIONAL_TEXT_KEY: True}
        )
    )
    renderer.handle(TextMessageContentEvent(message_id="m1", delta="buffered"))
    renderer.handle(
        CustomEvent(name=EVENT_ANSWER, value={"status": "accepted", "messageIds": ["m1"]})
    )
    renderer.handle(
        RunFinishedEvent(thread_id="t", run_id="r", outcome=RunFinishedCancelledOutcome())
    )
    assert out.getvalue() == ""
    assert not renderer.wrote_text

    out2, err2 = io.StringIO(), io.StringIO()
    truncated = PlainAnswerRenderer(out2, err2)
    truncated.handle(
        TextMessageStartEvent(
            message_id="m2", role="assistant", metadata={PROVISIONAL_TEXT_KEY: True}
        )
    )
    truncated.handle(TextMessageContentEvent(message_id="m2", delta="unflushed"))
    truncated.handle(CustomEvent(name=EVENT_ANSWER, value={"status": "bogus"}))
    truncated.handle(CustomEvent(name="other.event", value={"status": "accepted"}))
    assert parse_answer_disposition(CustomEvent(name=EVENT_ANSWER, value={"status": "bad"})) is None
    assert parse_answer_disposition(CustomEvent(name="other.event", value={})) is None
    assert out2.getvalue() == ""
    assert not truncated.wrote_text

    out3, err3 = io.StringIO(), io.StringIO()
    empty_cand = PlainAnswerRenderer(out3, err3)
    empty_cand.handle(
        TextMessageStartEvent(
            message_id="m3", role="assistant", metadata={PROVISIONAL_TEXT_KEY: True}
        )
    )
    empty_cand.handle(TextMessageEndEvent(message_id="m3"))
    empty_cand.handle(
        CustomEvent(name=EVENT_ANSWER, value={"status": "accepted", "messageIds": ["m3"]})
    )
    empty_cand.handle(RunFinishedEvent(thread_id="t", run_id="r"))
    assert out3.getvalue() == ""
    assert not empty_cand.wrote_text

    out4, err4 = io.StringIO(), io.StringIO()
    ordinary = PlainAnswerRenderer(out4, err4)
    ordinary.handle(TextMessageStartEvent(message_id="m4", role="assistant"))
    ordinary.handle(TextMessageContentEvent(message_id="m4", delta="partial"))
    ordinary.handle(RunErrorEvent(message="boom"))
    assert out4.getvalue() == "partial"
    assert ordinary.wrote_text
    assert ordinary.exit_code == 1
    assert "Error: boom" in err4.getvalue()
