"""Tests for speculative read diagnostics, delayed claims, evictions, eager mode, and privacy."""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic_ai import Agent, ModelMessage, RunContext
from pydantic_ai.messages import (
    CompactionEndEvent,
    CompactionPart,
    CompactionRecord,
    ModelRequest,
    ModelResponse,
    RequestUsage,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness import CodeMode, FileSystem
from pydantic_ai_harness.code_mode import (
    SpeculativeCallClaimedEvent,
    SpeculativeCallEvictedEvent,
    SpeculativeCallMissedEvent,
)

from py_agent.config import PySettings
from py_agent.core.agent.diagnostics import (
    SessionDiagnosticsCapability,
    SessionDiagnosticsStore,
)
from py_agent.core.session.info import protocol_diagnostics
from py_agent.plugins.workspace import local_workspace


def _run_context(conversation_id: str | None) -> RunContext[None]:
    return RunContext(
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        conversation_id=conversation_id,
        run_id="run-1",
    )


async def test_scripted_speculation_events_deduplicate_and_preserve_privacy() -> None:
    store = SessionDiagnosticsStore(max_threads=2)
    cap = SessionDiagnosticsCapability(store=store)
    run_cap = await cap.for_run(_run_context("t1"))
    ctx = _run_context("t1")

    await run_cap.on_speculative_claimed(
        ctx,
        SpeculativeCallClaimedEvent(
            launch_id="launch-secret-1",
            nested_tool_call_id="nested-1",
            wrapped_tool_name="read_file",
            ready_at_claim=True,
            elapsed_ms=4.2,
        ),
    )
    await run_cap.on_speculative_claimed(
        ctx,
        SpeculativeCallClaimedEvent(
            launch_id="launch-secret-1",
            nested_tool_call_id="nested-1",
            wrapped_tool_name="read_file",
            ready_at_claim=True,
            elapsed_ms=4.2,
        ),
    )
    await run_cap.on_speculative_claimed(
        ctx,
        SpeculativeCallClaimedEvent(
            launch_id="launch-delayed-2",
            nested_tool_call_id="nested-2",
            wrapped_tool_name="read_file",
            ready_at_claim=False,
            elapsed_ms=19.5,
        ),
    )
    await run_cap.on_speculative_missed(
        ctx,
        SpeculativeCallMissedEvent(
            sandbox_function_name="read_file",
            wrapped_tool_name="read_file",
            nested_tool_call_id="nested-miss-1",
        ),
    )
    await run_cap.on_speculative_missed(
        ctx,
        SpeculativeCallMissedEvent(
            sandbox_function_name="read_file",
            wrapped_tool_name="read_file",
            nested_tool_call_id="nested-miss-1",
        ),
    )
    await run_cap.on_speculative_evicted(
        ctx,
        SpeculativeCallEvictedEvent(
            launch_id="launch-evict-3",
            wrapped_tool_name="read_file",
            state="ready",
        ),
    )
    await run_cap.on_speculative_evicted(
        ctx,
        SpeculativeCallEvictedEvent(
            launch_id="launch-evict-3",
            wrapped_tool_name="read_file",
            state="ready",
        ),
    )

    no_thread = _run_context(None)
    await run_cap.on_speculative_claimed(
        no_thread,
        SpeculativeCallClaimedEvent(
            launch_id="ignored-1",
            nested_tool_call_id="ignored-n1",
            wrapped_tool_name="read_file",
            ready_at_claim=True,
            elapsed_ms=1.0,
        ),
    )
    await run_cap.on_speculative_missed(
        no_thread,
        SpeculativeCallMissedEvent(
            sandbox_function_name="read_file",
            wrapped_tool_name="read_file",
            nested_tool_call_id="ignored-miss",
        ),
    )
    await run_cap.on_speculative_evicted(
        no_thread,
        SpeculativeCallEvictedEvent(
            launch_id="ignored-evict",
            wrapped_tool_name="read_file",
            state="pending",
        ),
    )

    rows = protocol_diagnostics(store, "t1")
    assert len(rows) == 1
    work = rows[0]
    assert work.scope == "parent"
    assert work.claimed == 2
    assert work.ready_at_claim == 1
    assert work.misses == 1
    assert work.evictions == 1

    dumped = json.dumps([item.model_dump(mode="json") for item in rows])
    for forbidden in (
        "launch-secret-1",
        "launch-delayed-2",
        "launch-evict-3",
        "nested-1",
        "nested-miss-1",
        "read_file",
        "t1",
    ):
        assert forbidden not in dumped

    store.record_claimed("t2", "parent", ready_at_claim=False)
    store.record_claimed("t3", "parent", ready_at_claim=True)
    assert store.snapshot("t1") == ()


async def test_compaction_end_event_marks_subsequent_drop_as_compaction() -> None:
    now = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
    store = SessionDiagnosticsStore(clock=lambda: now)
    cap = await SessionDiagnosticsCapability(store=store).for_run(_run_context("c1"))
    model = TestModel(profile=ModelProfile(default_cache_retention=timedelta(minutes=5)))
    req_ctx = ModelRequestContext(
        model=model,
        messages=[ModelRequest(parts=[UserPromptPart(content="hi")])],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )
    ctx = _run_context("c1")
    await cap.after_model_request(
        ctx,
        request_context=req_ctx,
        response=ModelResponse(
            parts=[TextPart("ok")],
            usage=RequestUsage(input_tokens=8500, cache_write_tokens=8000),
            provider_name="anthropic",
            model_name="claude-sonnet-4",
        ),
    )
    await cap.on_compaction_end(
        ctx,
        CompactionEndEvent(
            record=CompactionRecord(
                part=CompactionPart(content="summary"),
                handler="summarizing",
                reason="threshold",
                model_name="claude-sonnet-4",
                provider_name="anthropic",
                messages_before=10,
                messages_after=2,
                kept_from=0,
                part_message_index=0,
                part_index=0,
            ),
            tokens_before=8500,
            summary_tokens=500,
        ),
    )
    await cap.after_model_request(
        ctx,
        request_context=req_ctx,
        response=ModelResponse(
            parts=[TextPart("ok")],
            usage=RequestUsage(input_tokens=1500, cache_read_tokens=1000, cache_write_tokens=500),
            provider_name="anthropic",
            model_name="claude-sonnet-4",
        ),
    )
    rows = protocol_diagnostics(store, "c1")
    assert rows[0].cache[0].last_drop is not None
    assert rows[0].cache[0].last_drop.reason == "compaction"


@pytest.mark.parametrize("eager", [False, True])
async def test_code_mode_speculation_counts_ready_miss_and_eviction_without_eager_double_count(
    tmp_path: Path, *, eager: bool
) -> None:
    (tmp_path / "secret_alpha.txt").write_text("alpha contents\n", encoding="utf-8")
    (tmp_path / "secret_beta.txt").write_text("beta contents\n", encoding="utf-8")
    (tmp_path / "unused_branch.txt").write_text("never read\n", encoding="utf-8")

    store = SessionDiagnosticsStore()
    cap = SessionDiagnosticsCapability(store=store)
    step = 0

    async def stream_fn(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        nonlocal step
        _ = (messages, info)
        step += 1
        if step == 1:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "a = await read_file(path=\\"secret_alpha.txt\\")\\n',
                    tool_call_id="c1",
                )
            }
            await asyncio.sleep(0.05)
            yield {
                0: DeltaToolCall(
                    json_args=(
                        'dyn = \\"secret_beta.txt\\"\\n'
                        "b = await read_file(path=dyn)\\n"
                        "if False:\\n"
                        '    await read_file(path=\\"unused_branch.txt\\")\\n'
                        'len(a) + len(b)\\n"}'
                    ),
                    tool_call_id="c1",
                )
            }
        else:
            yield "finished"

    settings = PySettings(workspace=tmp_path)
    agent = Agent(
        FunctionModel(stream_function=stream_fn),
        capabilities=[
            local_workspace(settings),
            FileSystem(),
            CodeMode(speculate=("read_file",), eager=eager),
            cap,
        ],
    )
    async with agent.run_stream_events("inspect files", conversation_id="spec-thread") as events:
        async for _ in events:
            pass

    rows = protocol_diagnostics(store, "spec-thread")
    assert len(rows) == 1
    work = rows[0]
    assert work.scope == "parent"
    assert work.claimed == 1
    assert work.ready_at_claim == 1
    assert work.misses == 1
    assert work.evictions == 1

    serialized = json.dumps([item.model_dump(mode="json") for item in rows])
    for private_value in (
        "secret_alpha.txt",
        "secret_beta.txt",
        "unused_branch.txt",
        "alpha contents",
        "read_file",
        "spec-thread",
    ):
        assert private_value not in serialized
