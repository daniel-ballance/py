"""A single ACP session owns its runtime, selection and foreground turn.

A session accepts its next prompt from the moment it reports idle. On ACP v2 a prompt that
overlaps a turn is held and runs next, in order. Cancelling drops held prompts. ACP v1, and a
turn running in another process, refuse the overlap instead. That refusal uses the wording
clients such as T3 Code recognise as a busy agent and retry.

A prompt counts as inserted once its user message is reported. Until then a failure or a
cancellation is an error response with no updates. A prompt sent with an idempotency key gets
a message ID derived from that key, so the saved transcript itself records which keys ran.
"""

import asyncio
import logging
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from acp import RequestError
from acp.experimental.v2 import schema as acp
from ag_ui.core import BaseEvent, CustomEvent, RunErrorEvent, RunFinishedEvent

from py_agent.interfaces.acp.config import DISCOVERY_SECONDS, Controls
from py_agent.interfaces.acp.content import Block
from py_agent.interfaces.acp.events import Projection, Update, usage
from py_agent.interfaces.acp.interaction import Peer, interact
from py_agent.interfaces.acp.turns import (
    Turn,
    consume_exception,
    failed,
    keyed_message_id,
    prepare,
    request_cancelled,
    turn_error,
)
from py_agent.protocol import AgentRuntime, CompactionAdmission, ConcurrentRunError

BUSY = "Agent is already processing a prompt in this session."


@dataclass
class Session:
    runtime: AgentRuntime
    controls: Controls
    client: Peer
    forms: bool
    commands: list[acp.AvailableCommand]
    task: asyncio.Task[acp.IdleSessionStateUpdate] | None = None
    cancelled: bool = False
    started: bool = False
    busy: bool = False
    discovery: asyncio.Task[None] | None = None
    held: deque[Turn] = field(default_factory=deque)
    keyed: dict[str, Turn] = field(default_factory=dict)
    recorded: frozenset[str] | None = None

    def refresh_models(self, provider: str | None) -> None:
        """Refresh a new session without holding up its first prompt."""
        self.discovery = asyncio.create_task(self._discover(provider))

    async def _discover(self, provider: str | None) -> None:
        try:
            async with asyncio.timeout(DISCOVERY_SECONDS):
                rows = await self.runtime.catalog.list_models()
            if rows and self.controls.refresh(rows, provider):
                await self.send(acp.ConfigOptionUpdate(config_options=self.controls.options()))
        except Exception:
            logging.getLogger(__name__).debug("ACP catalog refresh failed", exc_info=True)

    @property
    def thread(self) -> str:
        return self.controls.info.thread_id

    async def send(self, update: Update) -> None:
        await self.client.session_update(self.thread, update)

    def require_idle(self) -> None:
        if self.busy and self.task is not None and not self.task.done():
            raise RequestError(-32600, BUSY)

    async def submit(self, blocks: Sequence[Block], key: str | None = None) -> str:
        """Insert one prompt, after any earlier ones, and return its message ID.

        A retry with the same key joins the first request instead of adding a prompt.
        """
        turn = None
        key_id = None
        if key is not None:
            key_id = keyed_message_id(self.thread, key)
            turn = self.keyed.get(key_id)
        if turn is None:
            turn = prepare(self.controls, blocks, key_id)
            if key_id is not None:
                self._remember(key_id, turn)
            if self.busy or self.held:
                self.held.append(turn)
            else:
                self._begin(turn)
        try:
            await asyncio.shield(turn.admitted)
        except asyncio.CancelledError:
            if not turn.admitted.done():
                self._withdraw(turn)
                raise
        return turn.message_id

    def _remember(self, key_id: str, turn: Turn) -> None:
        """Recognise a key while its session is open, unless the prompt was never inserted."""
        self.keyed[key_id] = turn

        def forget(future: asyncio.Future[None]) -> None:
            if future.cancelled() or future.exception() is not None:
                del self.keyed[key_id]

        turn.admitted.add_done_callback(forget)

    def _withdraw(self, turn: Turn) -> None:
        """Drop one prompt that has not been inserted, whether it is held or just starting."""
        if turn in self.held:
            self.held.remove(turn)
            turn.reject(request_cancelled())
        else:
            self._stop()

    async def _is_recorded(self, message_id: str) -> bool:
        """Look for a keyed prompt that an earlier connection already inserted."""
        if self.recorded is None:
            snapshot = await self.runtime.load_messages_snapshot(self.thread)
            self.recorded = frozenset(message.id for message in snapshot.messages)
        return message_id in self.recorded

    def start(
        self, blocks: Sequence[Block]
    ) -> tuple[str, asyncio.Task[acp.IdleSessionStateUpdate]]:
        """Run a prompt now, or refuse it as busy: ACP v1 has no reply for a held prompt."""
        self.require_idle()
        turn = prepare(self.controls, blocks)
        return turn.message_id, self._begin(turn)

    def _begin(self, turn: Turn) -> asyncio.Task[acp.IdleSessionStateUpdate]:
        self.cancelled = self.started = False
        self.busy = True
        self.task = asyncio.create_task(self._drive(turn))
        self.task.add_done_callback(consume_exception)
        self.task.add_done_callback(self._advance)
        return self.task

    def _advance(self, _finished: asyncio.Task[acp.IdleSessionStateUpdate]) -> None:
        """Start the oldest held prompt once the previous turn has reported idle."""
        if self.held and not self.busy:
            self._begin(self.held.popleft())

    def cancel(self) -> None:
        """Stop the running turn and drop every prompt still waiting behind it."""
        while self.held:
            self.held.popleft().reject(request_cancelled())
        self._stop()

    def _stop(self) -> None:
        if not self.cancelled and self.task is not None and not self.task.done():
            self.cancelled = True
            self.runtime.cancel(self.thread)
            if self.started:
                self.task.cancel()

    async def close(self) -> None:
        self.cancel()
        if self.discovery is not None:
            self.discovery.cancel()
            await asyncio.gather(self.discovery, return_exceptions=True)
        if self.task is not None:
            await asyncio.gather(self.task, return_exceptions=True)
        await self.runtime.__aexit__(None, None, None)

    async def _drive(self, turn: Turn) -> acp.IdleSessionStateUpdate:
        projection = Projection(Path(self.controls.info.workspace))
        idle = acp.IdleSessionStateUpdate(stop_reason="cancelled")
        if self.cancelled:
            self.busy = False
            turn.reject(request_cancelled())
            return idle
        self.started = True
        try:
            if turn.key_id is not None and await self._is_recorded(turn.key_id):
                self.busy = False
                turn.insert()
                return acp.IdleSessionStateUpdate()
            idle = await self._execute_admitted(turn, projection)
        except RequestError as exc:
            self.busy = False
            self.recorded = None
            turn.reject(exc)
            raise
        except asyncio.CancelledError:
            if not self.cancelled:
                self.runtime.cancel(self.thread)
        except Exception as exc:
            logging.getLogger(__name__).exception("ACP turn failed")
            idle = failed(f"Py could not complete the turn ({type(exc).__name__}).")
        finally:
            self.started = False
        if self.cancelled:
            idle = acp.IdleSessionStateUpdate(stop_reason="cancelled")
        if not turn.admitted.done():
            self.busy = False
            turn.reject(turn_error(idle))
            return idle
        try:
            for update in projection.finish(
                "cancelled" if idle.stop_reason == "cancelled" else "failed"
            ):
                await self.send(update)
        finally:
            self.busy = False
        await self.send(idle)
        return idle

    async def _execute_admitted(
        self, turn: Turn, projection: Projection
    ) -> acp.IdleSessionStateUpdate:
        request = turn.request
        parts = request.prompt.split(maxsplit=1)
        command, args = (parts[0] if parts else ""), (parts[1] if len(parts) > 1 else "")
        async with AsyncExitStack() as stack:
            if command == "/compact":
                if isinstance(self.runtime, CompactionAdmission):
                    try:
                        await stack.enter_async_context(self.runtime.enter_compaction(self.thread))
                    except ConcurrentRunError as exc:
                        raise RequestError(-32600, BUSY) from exc
                await self._announce_running(turn)
                return (
                    acp.IdleSessionStateUpdate(stop_reason="cancelled")
                    if self.cancelled
                    else await self._compact(args, projection)
                )
            if command.startswith("/skill:") and any(
                command == f"/{c.name}" for c in self.commands
            ):
                request.prompt = await self.runtime.render_skill_prompt(
                    command.removeprefix("/skill:"), args
                )
            try:
                stream = self.runtime.run_stream(request)
                if isinstance(stream, AsyncGenerator):
                    await stack.enter_async_context(aclosing(stream))
                first_event = await anext(stream, None)
            except ConcurrentRunError as exc:
                raise RequestError(-32600, BUSY) from exc
            await self._announce_running(turn)
            return (
                acp.IdleSessionStateUpdate(stop_reason="cancelled")
                if self.cancelled
                else await self._consume_events(first_event, stream, projection)
            )

    async def _announce_running(self, turn: Turn) -> None:
        turn.insert()
        await self.send(acp.RunningSessionStateUpdate())
        await self.send(turn.echo)

    async def _consume_events(
        self,
        first_event: BaseEvent | None,
        stream: AsyncIterator[BaseEvent],
        projection: Projection,
    ) -> acp.IdleSessionStateUpdate:
        idle = None
        event = first_event
        while event is not None:
            if isinstance(event, (RunErrorEvent, RunFinishedEvent)):
                idle = await self._terminal(event)
            elif isinstance(event, CustomEvent):
                await interact(self.client, self.runtime, self.thread, event, forms=self.forms)
            else:
                for update in projection.event(event):
                    await self.send(update)
            event = await anext(stream, None)
        if idle is None:
            msg = "AG-UI stream ended without a terminal event."
            raise RuntimeError(msg)
        return idle

    async def _terminal(
        self, event: RunErrorEvent | RunFinishedEvent
    ) -> acp.IdleSessionStateUpdate:
        if isinstance(event, RunErrorEvent):
            error = event.message
        elif event.outcome is not None and event.outcome.type == "interrupt":
            error = "The runtime requested an unsupported interrupt."
        else:
            cancelled = event.outcome is not None and event.outcome.type == "cancelled"
            return acp.IdleSessionStateUpdate(
                stop_reason="cancelled" if cancelled else "end_turn", usage=usage(event)
            )
        return failed(error, usage(event))

    async def _compact(self, focus: str, projection: Projection) -> acp.IdleSessionStateUpdate:
        key = uuid4().hex
        projection.compaction_id = key
        await self.send(acp.SessionCompactionUpdate(compaction_id=key, status="in_progress"))
        summary = await self.runtime.compact_session(
            self.thread,
            focus=focus or None,
            model_override=self.controls.override,
            fast_mode=self.controls.fast,
        )
        if summary.compacted:
            text = f"History compacted to {summary.messages_after} messages."
        elif summary.skip_reason == "not_smaller":
            text = (
                "Compaction skipped: the replacement would not reduce estimated context. "
                "History unchanged."
            )
        else:
            text = "No compaction needed."
        await self.send(
            acp.SessionCompactionUpdate(
                compaction_id=key, status="completed", summary=[acp.TextContentBlock(text=text)]
            )
        )
        projection.compaction_id = None
        return acp.IdleSessionStateUpdate(stop_reason="end_turn")
