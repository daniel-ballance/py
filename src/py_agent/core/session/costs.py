"""Lifetime parent spend per thread, priced once per response across its run snapshots."""

import logging
import sqlite3
from dataclasses import dataclass, field

from pydantic_ai.messages import ModelResponse
from pydantic_ai_harness.step_persistence import StepStore

from py_agent.plugins.pricing import response_cost

type _ResponseKey = tuple[object, ...]
_log = logging.getLogger(__name__)


def _key(response: ModelResponse) -> _ResponseKey:
    """Identify a response in any snapshot; later snapshots repeat or compact away earlier ones."""
    usage = response.usage
    return (
        response.timestamp,
        response.provider_response_id,
        response.model_name,
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_tokens,
    )


@dataclass(slots=True)
class _ThreadCost:
    total: float = 0.0
    settled_runs: set[str] = field(default_factory=set)
    priced: set[_ResponseKey] = field(default_factory=set)


@dataclass(slots=True)
class SessionCosts:
    """Compaction drops responses from the latest history, so read every run's snapshot."""

    _threads: dict[str, _ThreadCost] = field(default_factory=dict)

    def get(self, thread_id: str) -> float | None:
        """Return the last refreshed total, or `None` before this thread was read."""
        entry = self._threads.get(thread_id)
        return entry.total if entry is not None else None

    def forget(self, thread_id: str) -> None:
        self._threads.pop(thread_id, None)

    async def refresh(self, store: StepStore, thread_id: str) -> float:
        """Price responses from runs not yet settled here; cancelled and failed runs still cost.

        A busy or locked database keeps the last total: the footer must never fail a turn.
        """
        entry = self._threads.setdefault(thread_id, _ThreadCost())
        try:
            await self._scan(store, thread_id, entry)
        except sqlite3.Error:
            _log.warning("Session cost refresh skipped for %s", thread_id, exc_info=True)
        return entry.total

    async def _scan(self, store: StepStore, thread_id: str, entry: _ThreadCost) -> None:
        for record in await store.list_runs(conversation_id=thread_id):
            if record.run_id in entry.settled_runs:
                continue
            snapshot = await store.latest_snapshot(run_id=record.run_id, include_interrupted=True)
            if snapshot is None:
                continue
            if snapshot.state == "complete":
                entry.settled_runs.add(record.run_id)
            for message in snapshot.messages:
                if (
                    isinstance(message, ModelResponse)
                    and (key := _key(message)) not in entry.priced
                ):
                    entry.priced.add(key)
                    entry.total += response_cost(message)
