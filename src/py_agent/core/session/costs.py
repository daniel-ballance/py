"""Lifetime parent spend per thread, priced once per response across its run snapshots."""

import asyncio
import json
import logging
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from pydantic_ai.messages import ModelResponse
from pydantic_ai_harness.step_persistence import RunRecord, StepStore

from py_agent.plugins.pricing import pricing_version, response_cost
from py_agent.plugins.session_write import commit_if_permitted
from py_agent.protocol import ConcurrentRunError

_log = logging.getLogger(__name__)

_TABLES = (
    """
CREATE TABLE IF NOT EXISTS py_session_costs (
    thread TEXT NOT NULL, prices TEXT NOT NULL, key TEXT NOT NULL, cost REAL NOT NULL,
    PRIMARY KEY(thread, prices, key)
) WITHOUT ROWID
""",
    """
CREATE TABLE IF NOT EXISTS py_session_cost_runs (
    thread TEXT NOT NULL, prices TEXT NOT NULL, run_id TEXT NOT NULL,
    PRIMARY KEY(thread, prices, run_id)
) WITHOUT ROWID
""",
)


def _key(response: ModelResponse) -> str:
    """Identify a response in any snapshot; later snapshots repeat or compact away earlier ones."""
    usage = response.usage
    return json.dumps(
        [
            response.timestamp.isoformat(),
            response.provider_response_id,
            response.model_name,
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read_tokens,
        ]
    )


@dataclass(slots=True)
class _ThreadCost:
    total: float = 0.0
    restored: bool = False
    settled_runs: set[str] = field(default_factory=set)
    priced: dict[str, float] = field(default_factory=dict)
    unsaved: dict[str, float] = field(default_factory=dict)
    unsaved_runs: set[str] = field(default_factory=set)

    def add(self, priced: dict[str, float], settled: set[str], *, saved: bool = False) -> None:
        """Sum exactly, so a resumed total equals the live one whatever order it was priced in."""
        self.priced.update(priced)
        self.settled_runs.update(settled)
        if not saved:
            self.unsaved.update(priced)
            self.unsaved_runs.update(settled)
        self.total = math.fsum(self.priced.values())


class _Ledger:
    """What each settled run cost, kept beside its snapshots so a resume need not reread them.

    The snapshots stay the source of truth: a thread without rows is priced from its runs again,
    and a row is only ever added together with the run that produced it. Rows carry the price
    data that produced them, so new prices reprice a thread instead of mixing with old ones.
    A ledger that cannot be read or written only costs the time it would have saved.

    Only the runtime that ran a turn writes here, once that turn is over. A snapshot marked
    `complete` says its tool calls were answered, not that its run ended, so a reader that saved
    what it saw could settle a run another process is still paying for.
    """

    def __init__(self, database: Path) -> None:
        self._database = database

    def _open(self) -> sqlite3.Connection:
        """Attach to the store's file, never create it: an unused workspace keeps no database."""
        uri = f"{self._database.absolute().as_uri()}?mode=rw"
        return sqlite3.connect(uri, uri=True, timeout=30)

    async def restore(self, thread: str, entry: _ThreadCost) -> None:
        try:
            entry.add(*await asyncio.to_thread(self._load, thread), saved=True)
        except sqlite3.Error:
            _log.debug("Saved session costs unreadable for %s", thread, exc_info=True)
        else:
            entry.restored = True

    async def record(self, thread: str, entry: _ThreadCost) -> None:
        """Save what this process priced and settled; a failed write is retried next turn."""
        priced, settled = dict(entry.unsaved), set(entry.unsaved_runs)
        if not priced and not settled:
            return
        try:
            await commit_if_permitted(
                thread, lambda: asyncio.to_thread(self._save, thread, priced, settled)
            )
        except sqlite3.Error:
            _log.debug("Session costs not saved for %s", thread, exc_info=True)
        else:
            for key in priced:
                del entry.unsaved[key]
            entry.unsaved_runs -= settled

    async def discard(self, thread: str) -> None:
        try:
            await commit_if_permitted(thread, lambda: asyncio.to_thread(self._discard, thread))
        except sqlite3.Error:
            _log.debug("No saved session costs to discard for %s", thread, exc_info=True)

    def _load(self, thread: str) -> tuple[dict[str, float], set[str]]:
        with closing(self._open()) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_schema")}
            if not {"py_session_costs", "py_session_cost_runs"} <= tables:
                return {}, set()
            scope = (thread, pricing_version())
            priced = db.execute(
                "SELECT key, cost FROM py_session_costs WHERE thread = ? AND prices = ?", scope
            )
            runs = db.execute(
                "SELECT run_id FROM py_session_cost_runs WHERE thread = ? AND prices = ?", scope
            )
            return dict(priced.fetchall()), {row[0] for row in runs}

    def _save(self, thread: str, priced: dict[str, float], settled: set[str]) -> None:
        prices = pricing_version()
        with closing(self._open()) as db, db:
            for statement in _TABLES:
                db.execute(statement)
            db.executemany(
                "INSERT OR IGNORE INTO py_session_costs VALUES (?, ?, ?, ?)",
                [(thread, prices, key, cost) for key, cost in priced.items()],
            )
            db.executemany(
                "INSERT OR IGNORE INTO py_session_cost_runs VALUES (?, ?, ?)",
                [(thread, prices, run_id) for run_id in settled],
            )

    def _discard(self, thread: str) -> None:
        """Both tables are created together, so a database without them raises before deleting."""
        with closing(self._open()) as db, db:
            db.execute("DELETE FROM py_session_costs WHERE thread = ?", (thread,))
            db.execute("DELETE FROM py_session_cost_runs WHERE thread = ?", (thread,))


async def _price(
    store: StepStore, records: list[RunRecord], entry: _ThreadCost
) -> tuple[dict[str, float], list[str], set[str]]:
    """Price the runs not settled yet; return them oldest first, and which of them are complete."""
    priced: dict[str, float] = {}
    read: list[str] = []
    complete: set[str] = set()
    for record in records:
        if record.run_id in entry.settled_runs:
            continue
        snapshot = await store.latest_snapshot(run_id=record.run_id, include_interrupted=True)
        if snapshot is None:
            continue
        read.append(record.run_id)
        if snapshot.state == "complete":
            complete.add(record.run_id)
        for message in snapshot.messages:
            if (
                isinstance(message, ModelResponse)
                and (key := _key(message)) not in entry.priced
                and key not in priced
            ):
                priced[key] = response_cost(message)
    return priced, read, complete


@dataclass(slots=True)
class SessionCosts:
    """Compaction drops responses from the latest history, so read every run's snapshot.

    With a session database, each run is read once ever: what it cost is saved beside it.
    """

    database: str | Path | None = None
    _threads: dict[str, _ThreadCost] = field(default_factory=dict)
    _ledger: _Ledger | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.database is not None:
            self._ledger = _Ledger(Path(self.database))

    def get(self, thread_id: str) -> float | None:
        """Return the last refreshed total, or `None` before this thread was read."""
        entry = self._threads.get(thread_id)
        return entry.total if entry is not None else None

    def forget(self, thread_id: str) -> None:
        self._threads.pop(thread_id, None)

    async def discard(self, thread_id: str) -> None:
        """Forget a deleted thread and drop its saved rows; a missing database has none."""
        self.forget(thread_id)
        if self._ledger is not None:
            await self._ledger.discard(thread_id)

    async def refresh(self, store: StepStore, thread_id: str, *, turn_ended: bool = False) -> float:
        """Price responses from runs not yet settled here; cancelled and failed runs still cost.

        Pass `turn_ended` once this runtime's own turn on the thread is over: its runs can no
        longer grow, so they are settled and saved. Any other read leaves the newest run open,
        since another process may still be running it, and saves nothing.

        A busy or locked database keeps the last total: the footer must never fail a turn.
        """
        entry = self._threads.setdefault(thread_id, _ThreadCost())
        try:
            await self._scan(store, thread_id, entry, turn_ended=turn_ended)
        except ConcurrentRunError:
            self.forget(thread_id)
            return 0.0
        except sqlite3.Error:
            _log.warning("Session cost refresh skipped for %s", thread_id, exc_info=True)
        return entry.total

    async def _scan(
        self, store: StepStore, thread_id: str, entry: _ThreadCost, *, turn_ended: bool
    ) -> None:
        records = await store.list_runs(conversation_id=thread_id)
        ledger = self._ledger if records else None
        if ledger is not None and not entry.restored:
            await ledger.restore(thread_id, entry)
        priced, read, complete = await _price(store, records, entry)
        entry.add(priced, complete.intersection(read if turn_ended else read[:-1]))
        if turn_ended and ledger is not None:
            await ledger.record(thread_id, entry)
