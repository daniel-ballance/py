"""The bounded clamp: identical to the Harness clamp, without its work on ordinary histories."""

import asyncio
from collections.abc import Callable
from copy import deepcopy

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic_ai import RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import ClampOversizedMessages

from py_agent.core.agent import clamp as clamp_mod
from py_agent.core.agent.clamp import ClampLongParts
from py_agent.core.agent.context import context_capabilities

_LIMIT = 600
_DENSE = '😀𐍈éЖ中{}[],:"0123456789aB3xY9+/_- \n'
"""Every kind of character the estimate charges above the prose rate, and ones that form runs."""
_KEEP = 5
"""Keep little enough that an oversized part of a few hundred characters really is cut."""
_TEXT = st.one_of(
    st.text(alphabet=_DENSE, max_size=_LIMIT),
    st.text(alphabet="😀𐍈", min_size=_LIMIT // 4, max_size=_LIMIT // 2),
)


async def _clamped(
    capability: ClampOversizedMessages[None], history: list[ModelMessage], *, shared: bool
) -> tuple[list[ModelMessage], list[ModelMessage]]:
    """Return what the model is sent and what the run keeps after one request's clamping."""
    kept = deepcopy(history)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage(), messages=kept)
    request = ModelRequestContext(
        model=TestModel(),
        messages=list(kept) if shared else deepcopy(history),
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )
    sent = (await capability.before_model_request(ctx, request)).messages
    return list(sent), kept


def _history(text: str, args: str | dict[str, object]) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content=text)]),
        ModelResponse(parts=[TextPart(content=text), ToolCallPart("run", args, "call-1")]),
        ModelRequest(parts=[UserPromptPart(content="next")]),
        ModelResponse(parts=[TextPart(content="short")]),
    ]


@settings(max_examples=300, deadline=None)
@given(
    text=_TEXT,
    args=st.one_of(_TEXT, st.dictionaries(st.text(max_size=4), _TEXT, max_size=2)),
    shared=st.booleans(),
)
@example(text="😀" * (_LIMIT // 3), args={}, shared=True)
@example(text="😀" * (_LIMIT // 3 + 1), args={}, shared=True)
@example(text="ok", args={"code": "𐍈" * (_LIMIT // 3)}, shared=False)
def test_bounded_clamp_matches_the_harness_clamp(
    text: str, args: str | dict[str, object], *, shared: bool
) -> None:
    history = _history(text, args)
    expected = asyncio.run(
        _clamped(
            ClampOversizedMessages(
                max_part_tokens=_LIMIT, keep_head_chars=_KEEP, keep_tail_chars=_KEEP
            ),
            history,
            shared=shared,
        )
    )
    bounded = ClampLongParts(max_part_tokens=_LIMIT, keep_head_chars=_KEEP, keep_tail_chars=_KEEP)
    assert asyncio.run(_clamped(bounded, history, shared=shared)) == expected


def test_the_property_above_sees_parts_clamped_on_both_sides_of_the_bound() -> None:
    plain = ClampOversizedMessages(
        max_part_tokens=_LIMIT, keep_head_chars=_KEEP, keep_tail_chars=_KEEP
    )
    under, over = (_history("😀" * (_LIMIT // 3 + extra), {}) for extra in (0, 1))
    assert asyncio.run(_clamped(plain, under, shared=True))[0] == under
    assert asyncio.run(_clamped(plain, over, shared=True))[0] != over


@pytest.mark.parametrize(
    "configure",
    [
        lambda: ClampLongParts(max_part_chars=40, keep_head_chars=_KEEP, keep_tail_chars=_KEEP),
        lambda: ClampLongParts(
            max_part_tokens=_LIMIT, max_part_chars=40, keep_head_chars=_KEEP, keep_tail_chars=_KEEP
        ),
        lambda: ClampLongParts(
            max_part_tokens=20, tokenizer=len, keep_head_chars=_KEEP, keep_tail_chars=_KEEP
        ),
    ],
)
async def test_limits_without_a_bound_always_take_the_full_path(
    configure: Callable[[], ClampLongParts],
) -> None:
    history = _history("x" * 150, {"code": "y" * 150})
    bounded = configure()
    plain = ClampOversizedMessages(
        max_part_tokens=bounded.max_part_tokens,
        max_part_chars=bounded.max_part_chars,
        tokenizer=bounded.tokenizer,
        keep_head_chars=bounded.keep_head_chars,
        keep_tail_chars=bounded.keep_tail_chars,
    )
    sent, kept = await _clamped(bounded, history, shared=True)
    assert (sent, kept) == await _clamped(plain, history, shared=True)
    assert sent != history, "a part over the limit went out whole"


async def test_ordinary_history_is_sent_without_estimating_a_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capability = context_capabilities(None)[0]
    assert isinstance(capability, ClampLongParts)
    assert capability.max_part_tokens == 50_000

    def estimated(*_args: object, **_kwargs: object) -> bool:
        msg = "the clamp estimated a part that could not be oversized"
        raise AssertionError(msg)

    history = _history("😀" * (50_000 // 3), {"code": "print(1)\n" * 1_000})
    with monkeypatch.context() as mp:
        mp.setattr(ClampOversizedMessages, "_is_oversized", estimated)
        sent, kept = await _clamped(capability, history, shared=True)
    assert sent == kept == history
    assert all(new is old for new, old in zip(sent, kept, strict=True))

    runaway = _history("😀" * (50_000 // 3 + 1), {})
    sent, kept = await _clamped(capability, runaway, shared=True)
    assert sent == kept != runaway, "a runaway part must still be clamped in the run's history"
    assert clamp_mod.ClampLongParts.strategy_id == ClampOversizedMessages.strategy_id
