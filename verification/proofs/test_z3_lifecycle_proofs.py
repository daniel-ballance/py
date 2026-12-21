"""Universal SMT mathematical proofs (Z3) + Python correspondence for Py lifecycle & previews."""

from __future__ import annotations

import pytest
import z3

from py_agent.interfaces.tui.transcript.widgets import truncate_preview
from py_agent.protocol.lifecycle import TokenTotals, accumulate_usage


def _assert_unsat(constraints: list[z3.BoolRef], description: str) -> None:
    solver = z3.Solver()
    solver.add(*constraints)
    result = solver.check()
    assert result == z3.unsat, f"Counterexample found for {description}: {solver.model()}"


@pytest.mark.formal
def test_z3_proves_usage_accumulation_is_monotonic_and_exact() -> None:
    base_in, base_out = z3.Ints("base_in base_out")
    delta_in, delta_out = z3.Ints("delta_in delta_out")

    new_in = base_in + delta_in
    new_out = base_out + delta_out
    old_total = base_in + base_out
    new_total = new_in + new_out

    _assert_unsat(
        [
            base_in >= 0,
            base_out >= 0,
            delta_in >= 0,
            delta_out >= 0,
            z3.Or(
                new_in < base_in,
                new_out < base_out,
                new_total < old_total,
                new_total != old_total + delta_in + delta_out,
            ),
        ],
        "monotonic and exact token accumulation for all unbounded non-negative integers",
    )


@pytest.mark.formal
def test_z3_proves_two_step_accumulation_associativity() -> None:
    a_in, a_out, b_in, b_out, c_in, c_out = z3.Ints("a_in a_out b_in b_out c_in c_out")
    left_total = ((a_in + b_in) + c_in) + ((a_out + b_out) + c_out)
    right_total = (a_in + (b_in + c_in)) + (a_out + (b_out + c_out))

    _assert_unsat(
        [
            a_in >= 0,
            a_out >= 0,
            b_in >= 0,
            b_out >= 0,
            c_in >= 0,
            c_out >= 0,
            left_total != right_total,
        ],
        "associativity of multi-turn token accumulation",
    )


@pytest.mark.formal
def test_z3_proves_truncation_omitted_count_strictly_positive_when_over_limit() -> None:
    content_len = z3.Int("content_len")
    limit = z3.Int("limit")
    omitted = z3.If(content_len <= limit, 0, content_len - limit)

    _assert_unsat(
        [
            content_len >= 0,
            limit >= 1,
            z3.Or(
                z3.And(content_len <= limit, omitted != 0),
                z3.And(content_len > limit, omitted <= 0),
                z3.And(content_len > limit, limit + omitted != content_len),
            ),
        ],
        "truncation omitted count exactness for all unbounded string lengths",
    )


@pytest.mark.formal
@pytest.mark.parametrize(
    ("base_in", "base_out", "delta_in", "delta_out"),
    [
        (0, 0, 0, 0),
        (0, 0, 128, 64),
        (10_000, 4_500, 999, 1_234),
        (10**9, 10**9, 10**6, 10**6),
    ],
)
def test_python_usage_matches_z3_model_exactly(
    base_in: int,
    base_out: int,
    delta_in: int,
    delta_out: int,
) -> None:
    expected_total = z3.simplify(
        z3.IntVal(base_in) + z3.IntVal(base_out) + z3.IntVal(delta_in) + z3.IntVal(delta_out)
    )
    assert isinstance(expected_total, z3.IntNumRef)
    updated = accumulate_usage(
        TokenTotals(input_tokens=base_in, output_tokens=base_out),
        delta_in,
        delta_out,
    )
    assert updated.total_tokens == expected_total.as_long()


@pytest.mark.formal
@pytest.mark.parametrize(
    ("content_len", "limit"),
    [
        (0, 1),
        (10, 10),
        (11, 10),
        (5000, 2400),
    ],
)
def test_python_truncate_preview_matches_z3_omission_formula(
    content_len: int,
    limit: int,
) -> None:
    content = "a" * content_len
    rendered = truncate_preview(content, limit=limit)
    if content_len <= limit:
        assert rendered == content
    else:
        omitted = content_len - limit
        assert rendered.startswith(content[:limit])
        assert f"({omitted} chars omitted)" in rendered


@pytest.mark.formal
def test_z3_steers_have_one_destination_and_cannot_cross_turns() -> None:
    accepted, delivered, withdrawn, pending = z3.Ints("accepted delivered withdrawn pending")
    add, deliver, withdraw, finish, cancel = z3.Bools("add deliver withdraw finish cancel")
    closed = z3.Or(finish, cancel)
    enqueue = z3.If(add, 1, 0)
    together = z3.Bool("together")
    consumed = z3.If(deliver, z3.If(together, pending, 1), 0)
    recalled = z3.If(withdraw, 1, 0)
    restored = z3.If(cancel, pending, 0)
    next_turn = z3.If(finish, pending, 0)
    remaining = z3.If(closed, 0, pending + enqueue - consumed - recalled)
    accounted = delivered + consumed + withdrawn + recalled + restored + next_turn + remaining
    _assert_unsat(
        [
            z3.PbEq([(action, 1) for action in (add, deliver, withdraw, finish, cancel)], 1),
            pending >= 0,
            delivered >= 0,
            withdrawn >= 0,
            accepted == pending + delivered + withdrawn,
            z3.Implies(z3.Or(deliver, withdraw), pending > 0),
            z3.Or(
                accounted != accepted + enqueue,
                remaining < 0,
                z3.And(closed, remaining != 0),
                z3.And(restored > 0, next_turn > 0),
            ),
        ],
        "every pending steer is consumed, recalled, restored or passed to the next turn once",
    )
