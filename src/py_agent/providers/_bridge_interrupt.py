"""Interrupt a bridged backend's turn in place instead of discarding its session.

Agentic CLIs (Claude Code, Antigravity) keep their own transcript and prompt cache. When the user
steers or cancels, the turn is interrupted and the backend closes it; the next prompt then goes to
the same session. Tearing the process down instead would force a replay of Py's whole history.
"""

import asyncio
from abc import ABC, abstractmethod

from py_agent.providers._common import shielded_reset

INTERRUPTED_REASON = "Interrupted by the user."
INTERRUPT_TIMEOUT_SECONDS = 1.0
SETTLE_TIMEOUT_SECONDS = 15.0


class InterruptibleTurnMixin(ABC):
    """Shared steer/cancel handling for queue-suspended bridged sessions."""

    _turn_in_progress: bool
    _interrupting: bool
    _needs_reconnect: bool

    @abstractmethod
    async def _interrupt_backend(self) -> None:
        """Send the backend's interrupt request, raising OSError/RuntimeError if it fails."""

    @abstractmethod
    def _release_pending_calls(self, reason: str) -> None:
        """Fail every bridged tool call the backend is still waiting on."""

    @abstractmethod
    def _turn_task(self) -> asyncio.Task[None] | None:
        """Return the task reading the backend's current turn, if any."""

    @abstractmethod
    def _is_connected(self) -> bool:
        """Return True while a backend session is open."""

    @abstractmethod
    def _wake_consumers(self) -> None:
        """Unblock a stream consumer waiting on the event queue."""

    @abstractmethod
    def _discard_queued(self) -> None:
        """Drop events left over from an interrupted turn."""

    async def _interrupt(self) -> None:
        self._interrupting = True
        try:
            async with asyncio.timeout(INTERRUPT_TIMEOUT_SECONDS):
                await self._interrupt_backend()
        except OSError, RuntimeError, TimeoutError:
            self._needs_reconnect = True
        finally:
            self._release_pending_calls(INTERRUPTED_REASON)

    async def cancel_stream(self) -> None:
        """Interrupt the streaming turn in place and wake waiting stream consumers."""
        try:
            if self._turn_in_progress and not self._interrupting:
                await self._interrupt()
        finally:
            self._wake_consumers()

    async def abandon_step(self) -> None:
        """Interrupt a turn whose step was abandoned mid-stream without discarding the session."""
        if self._turn_in_progress and not self._interrupting:
            await shielded_reset(self._interrupt)

    async def _settle_turn(self) -> bool:
        """Close a turn still in flight so a new prompt can follow it; False if it would not."""
        if self._turn_in_progress and not self._interrupting:
            await self._interrupt()
        task = self._turn_task()
        if task is not None and not task.done():
            await asyncio.wait({task}, timeout=SETTLE_TIMEOUT_SECONDS)
        self._discard_queued()
        return self._is_connected() and not self._turn_in_progress and not self._needs_reconnect
