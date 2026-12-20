"""Pure deterministic turn lifecycle state machine and monotonic token accounting."""

from dataclasses import dataclass, replace
from enum import StrEnum


class TurnPhase(StrEnum):
    """Discrete lifecycle phases for an interactive agent session."""

    IDLE = "idle"
    RUNNING = "running"
    CANCELLING = "cancelling"


class LifecycleError(ValueError):
    """Raised when an invalid session/turn lifecycle transition or negative usage occurs."""


class ConcurrentRunError(RuntimeError):
    """Raised when a run is requested for a thread that already has an active run."""


@dataclass(frozen=True, slots=True)
class TokenTotals:
    """Cumulative non-negative token counts for the active session."""

    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0:
            msg = "Token counts must be non-negative."
            raise LifecycleError(msg)

    @property
    def total_tokens(self) -> int:
        """Return total input plus output tokens."""
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class TurnState:
    """Immutable snapshot of a session's active turn phase and token counters."""

    session_id: str
    phase: TurnPhase = TurnPhase.IDLE
    completed_turns: int = 0
    tokens: TokenTotals = TokenTotals()
    pending_steers: int = 0

    @property
    def is_active(self) -> bool:
        """Return True while a turn is running or awaiting cancellation."""
        return self.phase != TurnPhase.IDLE


def accumulate_usage(
    totals: TokenTotals,
    input_delta: int,
    output_delta: int,
) -> TokenTotals:
    """Add non-negative per-turn usage deltas onto cumulative token totals."""
    if input_delta < 0 or output_delta < 0:
        msg = "Token deltas must be non-negative."
        raise LifecycleError(msg)
    return TokenTotals(
        input_tokens=totals.input_tokens + input_delta,
        output_tokens=totals.output_tokens + output_delta,
    )


def start_turn(state: TurnState) -> TurnState:
    """Transition an idle session into the running phase."""
    if state.phase != TurnPhase.IDLE:
        msg = f"Cannot start a turn while phase is {state.phase}."
        raise LifecycleError(msg)
    return TurnState(
        session_id=state.session_id,
        phase=TurnPhase.RUNNING,
        completed_turns=state.completed_turns,
        tokens=state.tokens,
    )


def request_steer(state: TurnState) -> TurnState:
    """Track an instruction awaiting the next request in the current turn."""
    if state.phase != TurnPhase.RUNNING:
        msg = "Steering requires a running turn."
        raise LifecycleError(msg)
    return replace(state, pending_steers=state.pending_steers + 1)


def delivery_count(pending: int, *, together: bool) -> int:
    """Size of the next FIFO delivery at a request or turn boundary."""
    return pending if together else min(1, pending)


def release_steer(state: TurnState, *, together: bool = False) -> TurnState:
    """Acknowledge a single delivery or withdrawal, or an entire request batch."""
    if state.phase != TurnPhase.RUNNING or state.pending_steers <= 0:
        msg = "No pending steer in a running turn."
        raise LifecycleError(msg)
    count = delivery_count(state.pending_steers, together=together)
    return replace(state, pending_steers=state.pending_steers - count)


def request_cancel(state: TurnState) -> TurnState:
    """Transition a running turn into the cancelling phase."""
    if state.phase != TurnPhase.RUNNING:
        msg = f"Cannot cancel a turn while phase is {state.phase}."
        raise LifecycleError(msg)
    return TurnState(
        session_id=state.session_id,
        phase=TurnPhase.CANCELLING,
        completed_turns=state.completed_turns,
        tokens=state.tokens,
    )


def finish_turn(
    state: TurnState,
    *,
    input_delta: int = 0,
    output_delta: int = 0,
) -> TurnState:
    """Complete a running or cancelling turn, returning to idle with updated counters."""
    if state.phase == TurnPhase.IDLE:
        msg = "Cannot finish a turn while phase is idle."
        raise LifecycleError(msg)
    updated_tokens = accumulate_usage(state.tokens, input_delta, output_delta)
    return TurnState(
        session_id=state.session_id,
        phase=TurnPhase.IDLE,
        completed_turns=state.completed_turns + 1,
        tokens=updated_tokens,
    )


def switch_session(state: TurnState, new_session_id: str) -> TurnState:
    """Switch only while idle. Reselecting the current session preserves its counters."""
    if state.phase != TurnPhase.IDLE:
        msg = f"Cannot switch session while phase is {state.phase}."
        raise LifecycleError(msg)
    cleaned = new_session_id.strip()
    if len(cleaned) == 0:
        msg = "Session identifier must be non-empty."
        raise LifecycleError(msg)
    if cleaned == state.session_id:
        return state
    return TurnState(
        session_id=cleaned,
        phase=TurnPhase.IDLE,
        completed_turns=0,
        tokens=TokenTotals(),
    )
