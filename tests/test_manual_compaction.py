"""Deterministic regression tests for manual compaction size checking."""

import pytest
from pydantic_ai import ModelAPIError
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.step_persistence import ContinuableSnapshot, InMemoryStepStore, RunRecord

from py_agent.core.agent.context import COMPACTED_TOOL_PLACEHOLDER
from py_agent.core.agent.native_history import prepare_manual_archive, restore_transcript
from py_agent.core.session.manual_compaction import should_accept_compaction
from py_agent.core.session.store import compact_thread_history, load_thread_history


def _pairs(count: int, *, user: str = "ask ", reply: str = "reply ") -> list[ModelMessage]:
    return [
        message
        for i in range(count)
        for message in (
            ModelRequest(parts=[UserPromptPart(f"{user}{i}")]),
            ModelResponse(parts=[TextPart(f"{reply}{i}")]),
        )
    ]


def _summary_model(text: str, *, context_window: int | None = 260) -> FunctionModel:
    def _respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(text)])

    profile = ModelProfile(context_window=context_window) if context_window is not None else None
    return FunctionModel(_respond, profile=profile)


def _sliding_model(*, context_window: int = 50) -> FunctionModel:
    def _fail(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelAPIError(model_name="test-summary", message="summary unavailable")

    return FunctionModel(_fail, profile=ModelProfile(context_window=context_window))


async def _seed(store: InMemoryStepStore, thread_id: str, messages: list[ModelMessage]) -> None:
    run_id = f"seed-{thread_id}"
    await store.register_run(
        RunRecord(run_id=run_id, conversation_id=thread_id, agent_name="py", metadata={})
    )
    await store.save_snapshot(
        ContinuableSnapshot(
            run_id=run_id,
            step_index=0,
            messages=messages,
            conversation_id=thread_id,
            agent_name="py",
            state="complete",
        )
    )


def test_should_accept_compaction_strictly_rejects_equal_size() -> None:
    before: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("alpha beta gamma delta")]),
        ModelResponse(parts=[TextPart("epsilon zeta eta theta")]),
    ]
    equal: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("alpha beta gamma delta")]),
        ModelResponse(parts=[TextPart("epsilon zeta eta theta")]),
    ]
    smaller: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart("short")])]
    larger: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("alpha beta gamma delta " * 20)])
    ]

    ok_eq, b_eq, c_eq = should_accept_compaction(before, equal)
    assert not ok_eq
    assert b_eq is not None
    assert b_eq == c_eq

    ok_sm, b_sm, c_sm = should_accept_compaction(before, smaller)
    assert ok_sm
    assert b_sm is not None
    assert c_sm is not None
    assert c_sm < b_sm

    ok_lg, b_lg, c_lg = should_accept_compaction(before, larger)
    assert not ok_lg
    assert b_lg is not None
    assert c_lg is not None
    assert c_lg > b_lg


@pytest.mark.parametrize(
    ("case", "summary_text", "expected_compacted", "expected_reason"),
    [
        ("smaller", "ask 0", True, None),
        ("equal", "ask 0 " + "a" * 76, False, "not_smaller"),
        ("larger", "Summary of prior context. " * 120, False, "not_smaller"),
    ],
)
async def test_manual_compaction_smaller_equal_and_larger_regression(
    case: str,
    summary_text: str,
    *,
    expected_compacted: bool,
    expected_reason: str | None,
) -> None:
    store = InMemoryStepStore()
    history = _pairs(15)
    await _seed(store, case, history)
    before_runs = await store.list_runs()

    result = await compact_thread_history(store, case, model=_summary_model(summary_text))

    assert result.compacted is expected_compacted
    assert result.skip_reason == expected_reason
    assert result.messages_before == 30
    assert result.cleared_tool_returns == 0
    assert result.estimated_tokens_before is not None
    assert result.estimated_tokens_candidate is not None

    after_runs = await store.list_runs()
    loaded = await load_thread_history(store, case)
    assert loaded is not None
    restored = await restore_transcript(store, loaded)

    if expected_compacted:
        assert result.estimated_tokens_candidate < result.estimated_tokens_before
        assert result.messages_after == 17
        new_runs = [r for r in after_runs if r.run_id not in {b.run_id for b in before_runs}]
        assert sorted(r.metadata.get("kind", "") for r in new_runs) == [
            "compaction_source",
            "manual_compaction",
        ]
        assert [m.parts for m in restored] == [m.parts for m in history]
    else:
        if case == "equal":
            assert result.estimated_tokens_candidate == result.estimated_tokens_before
        else:
            assert result.estimated_tokens_candidate > result.estimated_tokens_before
        assert result.messages_after == 30
        assert after_runs == before_runs
        assert loaded == history
        assert restored == history


async def test_usage_anchor_does_not_allow_oversized_summary() -> None:
    store = InMemoryStepStore()
    history = _pairs(15)
    history[-1] = ModelResponse(
        parts=[TextPart("reply 14")],
        usage=RequestUsage(input_tokens=9000, output_tokens=12),
    )
    await _seed(store, "usage-trap", history)
    before_runs = await store.list_runs()

    result = await compact_thread_history(
        store, "usage-trap", model=_summary_model("Summary of prior context. " * 120)
    )

    assert not result.compacted
    assert result.skip_reason == "not_smaller"
    assert await store.list_runs() == before_runs


async def test_retained_excerpts_tipping_short_summary_causes_rejection() -> None:
    store = InMemoryStepStore()
    history = _pairs(15)
    await _seed(store, "excerpts", history)
    before_runs = await store.list_runs()

    result = await compact_thread_history(store, "excerpts", model=_summary_model("brief"))

    assert not result.compacted
    assert result.skip_reason == "not_smaller"
    assert result.estimated_tokens_before is not None
    assert result.estimated_tokens_candidate is not None
    assert result.estimated_tokens_candidate >= result.estimated_tokens_before
    assert await store.list_runs() == before_runs


async def test_prior_compaction_boundary_measures_post_compaction_window_only() -> None:
    store = InMemoryStepStore()
    obsolete = _pairs(20, user="huge obsolete prompt " * 30, reply="huge obsolete reply " * 30)
    prior_boundary: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content="prior summary", kind="summary")])
    ]
    history = [*obsolete, *prior_boundary, *_pairs(15)]
    await _seed(store, "prior-boundary", history)
    before_runs = await store.list_runs()

    result = await compact_thread_history(
        store, "prior-boundary", model=_summary_model("Summary of prior context. " * 120)
    )

    assert not result.compacted
    assert result.skip_reason == "not_smaller"
    assert result.estimated_tokens_before is not None
    assert result.estimated_tokens_before < 200
    assert await store.list_runs() == before_runs


async def test_stripped_instructions_do_not_create_fake_savings() -> None:
    store = InMemoryStepStore()
    long_instructions = "standing system instructions " * 200
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(f"ask {i}")], instructions=long_instructions)
        if i % 2 == 0
        else ModelResponse(parts=[TextPart(f"reply {i // 2}")])
        for i in range(30)
    ]
    await _seed(store, "instructions", history)
    before_runs = await store.list_runs()

    result = await compact_thread_history(
        store, "instructions", model=_summary_model("Summary of prior context. " * 120)
    )

    assert not result.compacted
    assert result.skip_reason == "not_smaller"
    assert await store.list_runs() == before_runs


@pytest.mark.parametrize(("large", "expected_compacted"), [(False, False), (True, True)])
async def test_sliding_window_rejects_tiny_and_accepts_large_pairs(
    *, large: bool, expected_compacted: bool
) -> None:
    store = InMemoryStepStore()
    history = (
        _pairs(6, user="word " * 60, reply="resp " * 60)
        if large
        else _pairs(6, user="a", reply="b")
    )
    await _seed(store, "sw", history)
    before_runs = await store.list_runs()

    result = await compact_thread_history(store, "sw", model=_sliding_model())

    assert result.compacted is expected_compacted
    loaded = await load_thread_history(store, "sw")
    assert loaded is not None
    if expected_compacted:
        assert result.skip_reason is None
        assert [m.parts for m in await restore_transcript(store, loaded)] == [
            m.parts for m in history
        ]
    else:
        assert result.skip_reason == "not_smaller"
        assert await store.list_runs() == before_runs
        assert loaded == history


@pytest.mark.parametrize(
    ("case", "payload", "expected_compacted", "expected_reason"),
    [
        ("larger", "ok", False, "not_smaller"),
        ("equal", "x" * 114, False, "not_smaller"),
        ("smaller", "detail " * 80, True, None),
    ],
)
async def test_clear_tool_returns_growing_equal_and_shrinking(
    case: str, payload: str, *, expected_compacted: bool, expected_reason: str | None
) -> None:
    store = InMemoryStepStore()
    tool_return = ToolReturnPart(tool_name="run_code", content=payload, tool_call_id="c1")
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("run tool")]),
        ModelResponse(parts=[ToolCallPart(tool_name="run_code", args="{}", tool_call_id="c1")]),
        ModelRequest(parts=[tool_return]),
        ModelResponse(parts=[TextPart("done")]),
    ]
    await _seed(store, "clear", history)
    before_runs = await store.list_runs()

    result = await compact_thread_history(
        store, "clear", model=_summary_model("unused"), keep_recent_messages=0
    )

    assert result.compacted is expected_compacted
    assert result.skip_reason == expected_reason
    assert result.estimated_tokens_before is not None
    assert result.estimated_tokens_candidate is not None
    loaded = await load_thread_history(store, "clear")
    assert loaded is not None
    if expected_compacted:
        assert result.estimated_tokens_candidate < result.estimated_tokens_before
        assert result.cleared_tool_returns == 1
        assert COMPACTED_TOOL_PLACEHOLDER in str(loaded)
        assert not any(
            r.metadata.get("kind") == "compaction_source" for r in await store.list_runs()
        )
    else:
        if case == "equal":
            assert result.estimated_tokens_candidate == result.estimated_tokens_before
        else:
            assert result.estimated_tokens_candidate > result.estimated_tokens_before
        assert result.cleared_tool_returns == 0
        assert await store.list_runs() == before_runs
        assert loaded == history


def test_prepare_manual_archive_returns_none_without_compaction_part() -> None:
    history = _pairs(2)
    assert prepare_manual_archive(history, history) is None


def test_should_accept_compaction_treats_opaque_original_and_encrypted_only_as_incomparable() -> (
    None
):
    opaque_before: list[ModelMessage] = [
        ModelResponse(parts=[CompactionPart(encrypted_content="blob", provider_name="native-a")])
    ]
    encrypted_only = CompactionPart(
        content=None, encrypted_content="blob", kind="truncation", provider_name="native-a"
    )
    readable: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content="larger " * 100, kind="summary")])
    ]
    assert should_accept_compaction(opaque_before, readable) == (True, None, None)
    assert should_accept_compaction(readable, [ModelResponse(parts=[encrypted_only])]) == (
        True,
        None,
        None,
    )


@pytest.mark.parametrize("messages", [[], _pairs(1)])
async def test_ordinary_noop_on_empty_and_short_history(messages: list[ModelMessage]) -> None:
    store = InMemoryStepStore()
    if messages:
        await _seed(store, "noop", messages)
    before_runs = await store.list_runs()

    result = await compact_thread_history(store, "noop", model=_summary_model("unused"))

    assert not result.compacted
    assert result.skip_reason is None
    assert result.estimated_tokens_before is None
    assert result.estimated_tokens_candidate is None
    assert await store.list_runs() == before_runs


async def test_manual_sliding_window_retains_steer_excerpts_without_duplicating_opening() -> None:
    store = InMemoryStepStore()
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart("BLUEBIRD_OPENING")], run_id="r0"),
        ModelResponse(
            parts=[ToolCallPart(tool_name="run_code", args="{}", tool_call_id="c0")], run_id="r0"
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="run_code", content="data " * 120, tool_call_id="c0"),
                UserPromptPart("CANARY_STEER"),
            ],
            run_id="r0",
        ),
        ModelResponse(parts=[TextPart("done " * 120)], run_id="r0"),
        *_pairs(5, user="step " * 60, reply="resp " * 60),
    ]
    await _seed(store, "sw-excerpts", history)

    result = await compact_thread_history(
        store, "sw-excerpts", model=_sliding_model(context_window=2_000)
    )

    assert result.compacted is True
    assert result.skip_reason is None
    assert result.estimated_tokens_before is not None
    assert result.estimated_tokens_candidate is not None
    assert result.estimated_tokens_candidate < result.estimated_tokens_before
    loaded = await load_thread_history(store, "sw-excerpts")
    assert loaded is not None
    note = next(
        part
        for msg in loaded
        for part in msg.parts
        if isinstance(part, CompactionPart) and isinstance(part.content, str)
    )
    assert note.kind == "truncation"
    assert note.metadata is not None
    assert note.metadata["py_opening"] == "BLUEBIRD_OPENING"
    assert note.metadata["py_steers"] == ["CANARY_STEER"]
    assert isinstance(note.content, str)
    assert "CANARY_STEER" in note.content
    assert "BLUEBIRD_OPENING" not in note.content
    assert any(
        isinstance(part, UserPromptPart) and part.content == "BLUEBIRD_OPENING"
        for msg in loaded
        for part in msg.parts
    )
    assert [m.parts for m in await restore_transcript(store, loaded)] == [m.parts for m in history]
