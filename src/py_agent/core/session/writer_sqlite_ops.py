"""Low-level synchronous SQLite helpers for the rollback-journal writer coordinator."""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from py_agent.core.session.writers import (
    AbandonedOwner,
    PendingRecovery,
    WriterLease,
    WriterOwner,
)
from py_agent.protocol import ConcurrentRunError

SQLITE_BUSY_TIMEOUT = 0.05
SELECT_OWNER = (
    "SELECT thread_id, generation, instance_id, claim_id, pid, run_id, "
    "client_run_id, kind, claimed_at FROM session_writers WHERE thread_id = ?"
)
_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS session_writers (
        thread_id TEXT PRIMARY KEY,
        generation INTEGER NOT NULL,
        instance_id TEXT,
        claim_id TEXT,
        pid INTEGER,
        run_id TEXT,
        client_run_id TEXT,
        kind TEXT,
        claimed_at TEXT
    ) WITHOUT ROWID
    """,
    """
    CREATE TABLE IF NOT EXISTS pending_recovery (
        thread_id TEXT PRIMARY KEY,
        generation INTEGER NOT NULL,
        run_id TEXT NOT NULL,
        kind TEXT NOT NULL
    ) WITHOUT ROWID
    """,
)


@dataclass(frozen=True, slots=True)
class ClaimArgs:
    """Parameters passed into an atomic SQLite claim transaction."""

    thread_id: str
    expected: WriterOwner | None
    instance_id: str
    claim_id: str
    pid: int
    run_id: str
    client_run_id: str | None
    kind: str
    claimed_at: datetime


def open_coordinator(path: Path) -> sqlite3.Connection:
    """Open a rollback-journal SQLite connection with manual BEGIN IMMEDIATE control."""
    return sqlite3.connect(
        path, autocommit=True, check_same_thread=False, timeout=SQLITE_BUSY_TIMEOUT
    )


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the minimal two-table writer coordinator schema if absent."""
    for statement in _SCHEMA:
        conn.execute(statement)


def _parse_timestamp(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _as_int(value: object) -> int:
    if isinstance(value, int):
        return value
    return int(str(value))


def owner_from_row(row: tuple[object, ...]) -> WriterOwner:
    """Decode one `session_writers` SQLite row into an immutable WriterOwner."""
    return WriterOwner(
        thread_id=str(row[0]),
        generation=_as_int(row[1]),
        instance_id=str(row[2]) if row[2] is not None else None,
        claim_id=str(row[3]) if row[3] is not None else None,
        pid=_as_int(row[4]) if row[4] is not None else None,
        run_id=str(row[5]) if row[5] is not None else None,
        client_run_id=str(row[6]) if row[6] is not None else None,
        kind=str(row[7]) if row[7] is not None else None,
        claimed_at=_parse_timestamp(row[8]),
    )


def _owner_identity(owner: WriterOwner | None) -> tuple[object, ...] | None:
    if owner is None or not owner.is_active:
        return None
    return (owner.generation, owner.instance_id, owner.claim_id, owner.pid, owner.run_id)


def require_owner(conn: sqlite3.Connection, permit: WriterLease) -> None:
    """Verify the durable row still matches `permit` or raise ConcurrentRunError."""
    row = conn.execute(
        "SELECT generation, instance_id, claim_id, run_id FROM session_writers WHERE thread_id = ?",
        (permit.thread_id,),
    ).fetchone()
    if row != (permit.generation, permit.instance_id, permit.claim_id, permit.run_id):
        msg = "Session ownership was lost to another writer."
        raise ConcurrentRunError(msg)


def run_immediate[T](path: Path, body: Callable[[sqlite3.Connection], T]) -> T:
    """Run `body` inside a short BEGIN IMMEDIATE transaction and close the connection."""
    with closing(open_coordinator(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            ensure_schema(conn)
            result = body(conn)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        else:
            return result


def read_owner_sync(path: Path, thread_id: str) -> WriterOwner | None:
    """Read the owner row for `thread_id` without creating the database file."""
    if not path.is_file():
        return None
    with closing(open_coordinator(path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
        if "session_writers" not in tables:
            return None
        row = conn.execute(SELECT_OWNER, (thread_id,)).fetchone()
    return owner_from_row(row) if row is not None else None


def has_pending_sync(path: Path, thread_id: str) -> bool:
    """Return True if `pending_recovery` contains `thread_id` without creating the DB."""
    if not path.is_file():
        return False
    with closing(open_coordinator(path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
        if "pending_recovery" not in tables:
            return False
        row = conn.execute(
            "SELECT 1 FROM pending_recovery WHERE thread_id = ?", (thread_id,)
        ).fetchone()
    return row is not None


def _read_pending(conn: sqlite3.Connection, thread_id: str) -> PendingRecovery | None:
    row = conn.execute(
        "SELECT thread_id, generation, run_id, kind FROM pending_recovery WHERE thread_id = ?",
        (thread_id,),
    ).fetchone()
    if row is None:
        return None
    return PendingRecovery(str(row[0]), int(row[1]), str(row[2]), str(row[3]))


def claim_body(
    conn: sqlite3.Connection, args: ClaimArgs
) -> tuple[int, AbandonedOwner | None, PendingRecovery | None] | None:
    """Atomically claim `args.thread_id` if its durable owner still matches `args.expected`."""
    row = conn.execute(SELECT_OWNER, (args.thread_id,)).fetchone()
    current = owner_from_row(row) if row is not None else None
    if (
        current is not None
        and current.is_active
        and _owner_identity(current) != _owner_identity(args.expected)
    ):
        return None
    new_gen = (current.generation + 1) if current is not None else 1
    pending = _read_pending(conn, args.thread_id)
    abandoned: AbandonedOwner | None = None
    if current is not None and current.is_active and current.run_id is not None:
        abandoned = AbandonedOwner(current.run_id, current.kind, current.claimed_at)
        if pending is None:
            conn.execute(
                "INSERT INTO pending_recovery VALUES (?, ?, ?, ?)",
                (args.thread_id, current.generation, current.run_id, current.kind or "turn"),
            )
    conn.execute(
        "INSERT INTO session_writers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(thread_id) DO UPDATE SET generation=excluded.generation, "
        "instance_id=excluded.instance_id, claim_id=excluded.claim_id, pid=excluded.pid, "
        "run_id=excluded.run_id, client_run_id=excluded.client_run_id, kind=excluded.kind, "
        "claimed_at=excluded.claimed_at",
        (
            args.thread_id,
            new_gen,
            args.instance_id,
            args.claim_id,
            args.pid,
            args.run_id,
            args.client_run_id,
            args.kind,
            args.claimed_at.isoformat(),
        ),
    )
    return new_gen, abandoned, pending


def begin_verified_tx(path: Path, permit: WriterLease) -> sqlite3.Connection:
    """Open a BEGIN IMMEDIATE gate transaction verified against `permit`."""
    if not path.is_file():
        msg = "Session ownership was lost to another writer."
        raise ConcurrentRunError(msg)
    conn = open_coordinator(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        ensure_schema(conn)
        require_owner(conn, permit)
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()
        raise
    return conn


def finish_tx(conn: sqlite3.Connection, *, commit: bool) -> None:
    """Commit or roll back an open gate transaction and always close the connection."""
    try:
        if conn.in_transaction:
            conn.execute("COMMIT" if commit else "ROLLBACK")
    finally:
        conn.close()


def release_body(conn: sqlite3.Connection, permit: WriterLease, *, clear_pending: bool) -> bool:
    """Conditionally clear ownership fields using an owner-qualified CAS."""
    cursor = conn.execute(
        "UPDATE session_writers SET instance_id=NULL, claim_id=NULL, pid=NULL, "
        "run_id=NULL, client_run_id=NULL, kind=NULL, claimed_at=NULL "
        "WHERE thread_id=? AND generation=? AND instance_id=? AND claim_id=? AND run_id=?",
        (permit.thread_id, permit.generation, permit.instance_id, permit.claim_id, permit.run_id),
    )
    released = cursor.rowcount == 1
    if released and clear_pending:
        conn.execute(
            "DELETE FROM pending_recovery WHERE thread_id=? AND generation=? AND run_id=?",
            (permit.thread_id, permit.generation, permit.run_id),
        )
    return released
