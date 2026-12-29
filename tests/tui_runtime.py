"""Scriptable TUI runtime with controlled admission, streaming and failures."""

import asyncio
from collections.abc import AsyncIterator
from typing import Self

from ag_ui.core import (
    BaseEvent,
    MessagesSnapshotEvent,
)

from py_agent.interfaces.tui import PyApp
from py_agent.protocol import (
    CompactionSummary,
    ForkResult,
    ModelCatalogEntry,
    ReloadSummary,
    RunRequest,
    SessionInfo,
    SessionSummary,
    SkillSummary,
)


async def finish_turn(app: PyApp) -> None:
    if app._active_task is not None:
        await app._active_task


class ScriptedRuntime:
    """Runtime stub supporting controlled failures, slow turns, and cancel() return toggles."""

    def __init__(
        self,
        *,
        events: list[BaseEvent] | None = None,
        raise_on_stream: Exception | None = None,
        cancel_succeeds: bool = True,
        gate: asyncio.Event | None = None,
    ) -> None:
        self._events = events if events is not None else []
        self._raise_on_stream = raise_on_stream
        self._cancel_succeeds = cancel_succeeds
        self._gate = gate
        self._model = "remote:gpt-6.3-astra"
        self._workspace = "/remote/workspace"
        self.started = asyncio.Event()
        self.new_session_calls = 0
        self.received_prompts: list[str] = []
        self.requests: list[RunRequest] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb, /) -> None:
        return None

    def session_info(self, thread_id: str) -> SessionInfo:
        return SessionInfo(
            thread_id=thread_id,
            model=self._model,
            workspace=self._workspace,
            skills_count=2,
            tool_names=["run_code"],
        )

    async def run_stream(self, request: RunRequest, /) -> AsyncIterator[BaseEvent]:
        self.requests.append(request)
        self.received_prompts.append(request.prompt)
        if self._raise_on_stream is not None:
            self.started.set()
            if self._gate is not None:
                await self._gate.wait()
            raise self._raise_on_stream
        if len(self._events) > 0:
            yield self._events[0]
        self.started.set()
        if self._gate is not None:
            await self._gate.wait()
        for ev in self._events[1:]:
            yield ev

    async def steer(self, thread_id: str, request: object) -> bool:
        _ = thread_id, request
        return False

    def cancel(self, thread_id: str) -> bool:
        _ = thread_id
        return self._cancel_succeeds

    async def list_sessions(self) -> list[SessionSummary]:
        return [SessionSummary(thread_id="s-existing", run_count=1)]

    async def new_session(self) -> str:
        self.new_session_calls += 1
        return f"s-new-{self.new_session_calls}"

    async def load_messages_snapshot(self, thread_id: str) -> MessagesSnapshotEvent:
        _ = thread_id
        return MessagesSnapshotEvent(messages=[])

    async def compact_session(
        self,
        thread_id: str,
        *,
        keep_recent_messages: int | None = None,
        focus: str | None = None,
        model_override: str | None = None,
        fast_mode: bool | None = None,
    ) -> CompactionSummary:
        _ = keep_recent_messages, focus, model_override, fast_mode
        return CompactionSummary(
            thread_id=thread_id,
            messages_before=0,
            messages_after=0,
            cleared_tool_returns=0,
            compacted=False,
        )

    async def fork_session(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        label: str | None = None,
    ) -> ForkResult:
        _ = (run_id, label)
        msg = f"No checkpoint for {thread_id}"
        raise LookupError(msg)

    def list_skills(self) -> list[str]:
        return []

    async def list_skill_summaries(self) -> list[SkillSummary]:
        return []

    async def render_skill_prompt(self, skill_name: str, arguments: str = "") -> str:
        _ = arguments
        msg = f"Unknown skill: {skill_name}"
        raise LookupError(msg)

    @property
    def catalog(self) -> Self:
        return self

    async def list_models(self) -> list[ModelCatalogEntry]:
        return []

    async def rename_session(self, thread_id: str, label: str) -> SessionSummary:
        return SessionSummary(thread_id=thread_id, run_count=0, label=label)

    async def delete_session(self, thread_id: str) -> bool:
        _ = thread_id
        return True

    async def reload(self) -> ReloadSummary:
        return ReloadSummary(skills_count=0, agents_count=0, models_count=0, model="faulty:test")
