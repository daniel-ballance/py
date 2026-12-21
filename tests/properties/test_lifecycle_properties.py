"""Hypothesis property and stateful tests for TurnLifecycle and TUI formatters."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from py_agent.interfaces.tui.transcript.widgets import format_tool_args_markdown, truncate_preview
from py_agent.protocol import (
    LifecycleError,
    TokenTotals,
    TurnPhase,
    TurnState,
    accumulate_usage,
    finish_turn,
    request_cancel,
    start_turn,
    switch_session,
)

NON_NEGATIVE_INTS = st.integers(min_value=0, max_value=10_000_000)


@pytest.mark.property
@given(
    base_in=NON_NEGATIVE_INTS,
    base_out=NON_NEGATIVE_INTS,
    delta_in=NON_NEGATIVE_INTS,
    delta_out=NON_NEGATIVE_INTS,
)
def test_usage_accumulation_is_monotonic_and_exact(
    base_in: int,
    base_out: int,
    delta_in: int,
    delta_out: int,
) -> None:
    initial = TokenTotals(input_tokens=base_in, output_tokens=base_out)
    updated = accumulate_usage(initial, delta_in, delta_out)

    assert updated.input_tokens >= initial.input_tokens
    assert updated.output_tokens >= initial.output_tokens
    assert updated.total_tokens == updated.input_tokens + updated.output_tokens
    assert updated.total_tokens - initial.total_tokens == delta_in + delta_out


@pytest.mark.property
@given(
    delta_in=st.integers(min_value=-1_000_000, max_value=-1),
    delta_out=NON_NEGATIVE_INTS,
)
def test_usage_rejects_negative_input_deltas(delta_in: int, delta_out: int) -> None:
    with pytest.raises(LifecycleError):
        accumulate_usage(TokenTotals(), delta_in, delta_out)


@pytest.mark.property
@given(
    content=st.text(max_size=200),
    limit=st.integers(min_value=1, max_value=120),
)
def test_truncate_preview_preserves_short_text_and_bounds_prefix(
    content: str,
    limit: int,
) -> None:
    rendered = truncate_preview(content, limit=limit)
    if len(content) <= limit:
        assert rendered == content
    else:
        assert rendered.startswith(content[:limit])
        assert "chars omitted" in rendered


@pytest.mark.property
@given(
    tool_name=st.sampled_from(["run_code", "shell", "read_file", "custom"]),
    raw_args=st.text(max_size=120),
)
def test_format_tool_args_markdown_never_raises_on_arbitrary_input(
    tool_name: str,
    raw_args: str,
) -> None:
    formatted = format_tool_args_markdown(tool_name, raw_args)
    assert isinstance(formatted, str)
    assert len(formatted) > 0


class TurnLifecycleMachine(RuleBasedStateMachine):
    """Stateful exploration of all valid and invalid TurnLifecycle transitions."""

    def __init__(self) -> None:
        super().__init__()
        self.state = TurnState(session_id="sess-0")
        self.prev_session = self.state.session_id
        self.prev_turns = 0
        self.prev_total = 0

    @rule()
    def do_start(self) -> None:
        if self.state.phase == TurnPhase.IDLE:
            self.state = start_turn(self.state)
            assert self.state.phase == TurnPhase.RUNNING
        else:
            with pytest.raises(LifecycleError):
                start_turn(self.state)

    @rule()
    def do_cancel(self) -> None:
        if self.state.phase == TurnPhase.RUNNING:
            self.state = request_cancel(self.state)
            assert self.state.phase == TurnPhase.CANCELLING
        else:
            with pytest.raises(LifecycleError):
                request_cancel(self.state)

    @rule(
        in_delta=st.integers(min_value=0, max_value=10_000),
        out_delta=st.integers(min_value=0, max_value=10_000),
    )
    def do_finish(self, in_delta: int, out_delta: int) -> None:
        if self.state.is_active:
            before_turns = self.state.completed_turns
            before_total = self.state.tokens.total_tokens
            self.state = finish_turn(self.state, input_delta=in_delta, output_delta=out_delta)
            assert self.state.phase == TurnPhase.IDLE
            assert self.state.completed_turns == before_turns + 1
            assert self.state.tokens.total_tokens == before_total + in_delta + out_delta
        else:
            with pytest.raises(LifecycleError):
                finish_turn(self.state, input_delta=in_delta, output_delta=out_delta)

    @rule(session_num=st.integers(min_value=1, max_value=5))
    def do_switch(self, session_num: int) -> None:
        target = f"sess-{session_num}"
        if self.state.phase == TurnPhase.IDLE:
            self.state = switch_session(self.state, target)
            if target != self.prev_session:
                assert self.state == TurnState(target)
            else:
                assert self.state.completed_turns == self.prev_turns
                assert self.state.tokens.total_tokens == self.prev_total
            assert self.state.session_id == target
        else:
            with pytest.raises(LifecycleError):
                switch_session(self.state, target)

    @invariant()
    def invariants_hold(self) -> None:
        assert self.state.tokens.input_tokens >= 0
        assert self.state.tokens.output_tokens >= 0
        assert (
            self.state.tokens.total_tokens
            == self.state.tokens.input_tokens + self.state.tokens.output_tokens
        )
        assert self.state.completed_turns >= 0
        if self.state.session_id == self.prev_session:
            assert self.state.completed_turns >= self.prev_turns
            assert self.state.tokens.total_tokens >= self.prev_total
        self.prev_session = self.state.session_id
        self.prev_turns = self.state.completed_turns
        self.prev_total = self.state.tokens.total_tokens


TestTurnLifecycleStateMachine = pytest.mark.property(TurnLifecycleMachine.TestCase)
