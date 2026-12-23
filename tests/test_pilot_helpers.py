"""Unit tests for headless Pilot polling helpers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest

from tests.pilot_helpers import wait_until, wait_until_idle


class _DummyPilot:
    async def pause(self, delay: float | None = None) -> None:
        await asyncio.sleep(delay or 0.0)


@dataclass
class _DummySubmission:
    is_busy_locally: bool = False


@dataclass
class _DummyApp:
    _active_task: asyncio.Task[None] | None = None
    _submission: _DummySubmission = field(default_factory=_DummySubmission)
    _queued_prompts: list[object] = field(default_factory=list)


@pytest.mark.asyncio
async def test_wait_until_deadline_raises_assertion_error() -> None:
    pilot = _DummyPilot()
    with pytest.raises(AssertionError, match="Timed out waiting for readiness"):
        await wait_until(
            pilot,
            lambda: False,
            max_wait=0.05,
            interval=0.01,
            description="readiness",
        )


@pytest.mark.asyncio
async def test_wait_until_propagates_predicate_timeout_error() -> None:
    pilot = _DummyPilot()
    calls = 0

    def predicate() -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            return False
        msg = "backend RPC timed out"
        raise TimeoutError(msg)

    with pytest.raises(TimeoutError, match="backend RPC timed out"):
        await wait_until(
            pilot,
            predicate,
            max_wait=5.0,
            interval=0.01,
            description="readiness",
        )


@pytest.mark.asyncio
async def test_wait_until_idle_deadline_raises_assertion_error() -> None:
    pilot = _DummyPilot()
    app: Any = _DummyApp(_submission=_DummySubmission(is_busy_locally=True))
    with pytest.raises(AssertionError, match="Timed out waiting for PyApp to become idle"):
        await wait_until_idle(app, pilot, max_wait=0.05, interval=0.01)


@pytest.mark.asyncio
async def test_wait_until_idle_propagates_task_timeout_error() -> None:
    pilot = _DummyPilot()

    async def failing_turn() -> None:
        await asyncio.sleep(0.01)
        msg = "upstream provider timed out"
        raise TimeoutError(msg)

    task = asyncio.create_task(failing_turn())
    app: Any = _DummyApp(_active_task=task)
    with pytest.raises(TimeoutError, match="upstream provider timed out"):
        await wait_until_idle(app, pilot, max_wait=5.0, interval=0.01)


@pytest.mark.asyncio
async def test_wait_until_idle_propagates_or_allows_cancelled_task() -> None:
    pilot = _DummyPilot()
    gate = asyncio.Event()

    async def blocked_turn() -> None:
        await gate.wait()

    task_a = asyncio.create_task(blocked_turn())
    task_a.cancel()
    app_a: Any = _DummyApp(_active_task=task_a)
    with pytest.raises(asyncio.CancelledError):
        await wait_until_idle(app_a, pilot, max_wait=1.0, interval=0.01)

    task_b = asyncio.create_task(blocked_turn())
    task_b.cancel()
    app_b: Any = _DummyApp(_active_task=task_b)
    await wait_until_idle(app_b, pilot, max_wait=1.0, interval=0.01, allow_cancelled=True)
