"""Deterministic bounded polling helpers for headless Textual Pilot tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from py_agent.interfaces.tui import PyApp


async def wait_until(
    pilot: Any,
    predicate: Callable[[], bool],
    *,
    max_wait: float = 5.0,
    interval: float = 0.01,
    description: str = "condition",
) -> None:
    """Poll a state predicate while pumping Pilot frames until true or deadline."""
    if predicate():
        return
    try:
        async with asyncio.timeout(max_wait):
            while not predicate():
                await pilot.pause(interval)
    except TimeoutError as exc:
        msg = f"Timed out waiting for {description}"
        raise AssertionError(msg) from exc


async def wait_for_screen[ScreenT](
    app: PyApp,
    pilot: Any,
    screen_type: type[ScreenT],
    *,
    max_wait: float = 5.0,
) -> ScreenT:
    """Wait until `app.screen` is an instance of `screen_type` and return it."""
    await wait_until(
        pilot,
        lambda: isinstance(app.screen, screen_type) and app.screen.is_mounted,
        max_wait=max_wait,
        description=f"mounted screen {screen_type.__name__}",
    )
    assert isinstance(app.screen, screen_type)
    return app.screen


async def wait_for_screen_closed(
    app: PyApp,
    pilot: Any,
    screen_type: type[Any],
    *,
    max_wait: float = 5.0,
) -> None:
    """Wait until `app.screen` is no longer an instance of `screen_type`."""
    await wait_until(
        pilot,
        lambda: not isinstance(app.screen, screen_type),
        max_wait=max_wait,
        description=f"screen {screen_type.__name__} to close",
    )


def _is_idle(app: PyApp) -> bool:
    task = app._active_task
    return (
        not app._submission.is_busy_locally
        and not app._queued_prompts
        and (task is None or task.done())
    )


async def wait_until_idle(
    app: PyApp,
    pilot: Any,
    *,
    max_wait: float = 10.0,
    interval: float = 0.01,
) -> None:
    """Wait until active turns, pre-admission submissions, and queued follow-ups fully settle."""
    try:
        async with asyncio.timeout(max_wait):
            while True:
                if _is_idle(app):
                    await pilot.pause()
                    if _is_idle(app):
                        return
                await pilot.pause(interval)
    except TimeoutError as exc:
        msg = "Timed out waiting for PyApp to become idle"
        raise AssertionError(msg) from exc
