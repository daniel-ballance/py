"""SHIM(pydantic-ai-harness): Inspect per-run `RequireVerification` state before streaming.

`RequireVerification` decides whether to redirect a text answer only in `after_node_run`,
after the model has already streamed its text. Headless CLI plain mode needs to know before
a model request starts whether `RequireVerification` can still redirect that response, so
unverified candidate text is buffered while safe responses stream live.

Known gap: `RequireVerification._edited_before_resume` checks earlier turns in a resumed
approval run. Headless CLI never pauses for interactive approval, so this shim inspects
only the current run's recorded edits, verification results, attempts, and tool call counts.
If any private attribute is missing or changes shape, it conservatively returns `True`.

Remove when: review-by: 2027-06-01
"""

from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai_harness.require_verification import RequireVerification


@dataclass(frozen=True, slots=True)
class _VerificationState:
    edits: int
    results: dict[object, bool]
    attempts: int
    calls: int
    calls_at_redirect: int


def _exact_int(value: object) -> int | None:
    return value if type(value) is int else None


def _read_state[DepsT](
    capability: RequireVerification[DepsT], ctx: RunContext[DepsT] | None
) -> _VerificationState | None:
    getter = getattr(capability, "_ledger", None)
    if ctx is None or not callable(getter):
        return None
    try:
        ledger = getter(ctx)
    except UserError, TypeError, AttributeError:
        return None
    edits = _exact_int(getattr(ledger, "edits", None))
    attempts = _exact_int(getattr(ledger, "attempts", None))
    calls = _exact_int(getattr(ledger, "calls", None))
    calls_at_redirect = _exact_int(getattr(ledger, "calls_at_redirect", None))
    results = getattr(ledger, "results", None)
    if (
        edits is None
        or attempts is None
        or calls is None
        or calls_at_redirect is None
        or not isinstance(results, dict)
        or not all(type(passed) is bool for passed in results.values())
    ):
        return None
    return _VerificationState(
        edits=edits,
        results=results,
        attempts=attempts,
        calls=calls,
        calls_at_redirect=calls_at_redirect,
    )


def verification_may_redirect[DepsT](
    capability: RequireVerification[DepsT],
    ctx: RunContext[DepsT] | None = None,
    *,
    wrapped_up: bool,
) -> bool:
    """Return whether `RequireVerification` can still redirect the next text-only response."""
    state = _read_state(capability, ctx)
    if state is None:
        return True
    max_attempts = capability.max_attempts
    if wrapped_up or max_attempts <= 0 or state.attempts >= max_attempts:
        return False
    if state.attempts > 0 and state.calls <= state.calls_at_redirect:
        return False
    if state.edits <= 0:
        return False
    return not (len(state.results) > 0 and all(state.results.values()))
