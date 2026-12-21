"""Durable Harness work logs alongside the session snapshots and their FTS5 index."""

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolReturnPart
from pydantic_ai_harness.work_log import InMemoryWorkLogStore, WorkLogEntry, WorkLogRecord

from py_agent.plugins.session_write import commit_if_permitted

type _Calls = set[tuple[str | None, str]]

_TABLE = """
CREATE TABLE IF NOT EXISTS py_work_log (
    thread TEXT NOT NULL, seq INTEGER NOT NULL, key TEXT NOT NULL, record TEXT NOT NULL,
    PRIMARY KEY(thread, seq), UNIQUE(thread, key)
) WITHOUT ROWID
"""
_ENTRY = TypeAdapter(WorkLogEntry)
_RECORD = TypeAdapter(WorkLogRecord)


class SqliteWorkLog:
    """Assign each finished call one stable sequence number, including across processes."""

    def __init__(self, database: Path) -> None:
        self.database = database

    def locate(self, log_id: str) -> None:
        _ = log_id

    async def append(self, log_id: str, record: WorkLogRecord) -> int:
        return await asyncio.to_thread(self._append, log_id, record)

    def _append(self, thread: str, record: WorkLogRecord) -> int:
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute(_TABLE)
            db.execute(
                "INSERT OR IGNORE INTO py_work_log "
                "SELECT ?, COALESCE(MAX(seq), 0) + 1, ?, ? FROM py_work_log WHERE thread = ?",
                (thread, record["key"], json.dumps(record), thread),
            )
            row = db.execute(
                "SELECT seq FROM py_work_log WHERE thread = ? AND key = ?", (thread, record["key"])
            ).fetchone()
            return int(row[0])

    async def read(
        self, log_id: str, start: int = 1, stop: int | None = None
    ) -> list[WorkLogEntry]:
        return await asyncio.to_thread(self._read, log_id, start, stop)

    def _read(self, thread: str, start: int, stop: int | None) -> list[WorkLogEntry]:
        with closing(sqlite3.connect(self.database, timeout=30)) as db:
            db.execute(_TABLE)
            rows = db.execute(
                "SELECT seq, record FROM py_work_log "
                "WHERE thread = ? AND seq >= ? AND (? IS NULL OR seq < ?) ORDER BY seq",
                (thread, start, stop, stop),
            )
            return [_ENTRY.validate_python({**json.loads(text), "seq": n}) for n, text in rows]

    async def inherit(self, source: str, target: str, calls: _Calls) -> None:
        await commit_if_permitted(
            target, lambda: asyncio.to_thread(self._inherit, source, target, calls)
        )

    def _inherit(self, source: str, target: str, calls: _Calls) -> None:
        """Clone the selected calls in one transaction without loading the entire log."""
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute(_TABLE)
            db.create_function("selected", 2, lambda run, call: (run, call) in calls)
            db.execute(
                "INSERT INTO py_work_log SELECT ?, ROW_NUMBER() OVER (ORDER BY seq), key, record "
                "FROM py_work_log WHERE thread = ? AND selected(json_extract(record, '$.run_id'), "
                "COALESCE(json_extract(record, '$.parent_tool_call_id'), "
                "json_extract(record, '$.tool_call_id')))",
                (target, source),
            )

    async def discard(self, thread: str) -> None:
        await commit_if_permitted(thread, lambda: asyncio.to_thread(self._discard, thread))

    def _discard(self, thread: str) -> None:
        """Py keeps run tombstones, so the Harness run-deletion trigger does not fire."""
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master")}
            if "py_work_log" in tables:
                db.execute("DELETE FROM py_work_log WHERE thread = ?", (thread,))
            if "conversation_search_runs" in tables:
                db.execute(
                    "DELETE FROM conversation_search_messages WHERE run_id IN "
                    "(SELECT run_id FROM runs WHERE conversation_id = ?)",
                    (thread,),
                )
                db.execute(
                    "DELETE FROM conversation_search_runs WHERE run_id IN "
                    "(SELECT run_id FROM runs WHERE conversation_id = ?)",
                    (thread,),
                )


type Log = SqliteWorkLog | InMemoryWorkLogStore


def session_log(database: str | None) -> Log:
    return SqliteWorkLog(Path(database)) if database is not None else InMemoryWorkLogStore()


async def discard_log(log: Log, thread: str) -> None:
    if isinstance(log, SqliteWorkLog):
        await log.discard(thread)
    else:
        log.discard(thread)


def _is_interrupted_return(part: ToolReturnPart) -> bool:
    meta = part.metadata if isinstance(part.metadata, dict) else {}
    return (
        meta.get("pydantic_ai_synthesized_tool_return") is True
        or meta.get("py.tool_outcome") == "interrupted"
    )


def _completed_calls(history: list[ModelMessage]) -> _Calls:
    """Collect only real completed tool calls, excluding unanswered or synthesized crash parts."""
    open_calls: dict[str, str | None] = {}
    completed: _Calls = set()
    for message in history:
        if isinstance(message, ModelResponse):
            open_calls.update({call.tool_call_id: message.run_id for call in message.tool_calls})
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.tool_call_id in open_calls:
                run_id = open_calls.pop(part.tool_call_id)
                if not _is_interrupted_return(part):
                    completed.add((run_id, part.tool_call_id))
    return completed


async def inherit_log(log: Log, source: str, target: str, history: list[ModelMessage]) -> None:
    """Match both run and outer call IDs since a provider can reuse IDs in later turns."""
    calls = _completed_calls(history)
    if isinstance(log, SqliteWorkLog):
        await log.inherit(source, target, calls)
        return
    for entry in await log.read(source):
        if (entry["run_id"], entry["parent_tool_call_id"] or entry["tool_call_id"]) in calls:
            await log.append(target, _RECORD.validate_python(entry))
