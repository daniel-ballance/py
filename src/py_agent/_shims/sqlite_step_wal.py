"""SHIM(pydantic-ai-harness): Avoid last-close checkpoints after each SQLite step.

SqliteStepStore opens a connection per operation. Keep a separate idle connection
during active turns so SQLite needn't tear down its WAL after every call. Never
share it with the store or change transaction, checkpoint or durability settings.
Retire when Harness supports keeping its database open across steps without sharing
a connection between concurrent store calls.

Remove when: review-by: 2027-06-01
"""

import asyncio
import logging
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, closing
from pathlib import Path

_log = logging.getLogger(__name__)


def _open_anchor(path: Path) -> sqlite3.Connection | None:
    """Attach to an existing WAL file after the store has initialized the database."""
    conn = None
    try:
        conn = sqlite3.connect(
            f"{path.absolute().as_uri()}?mode=rw",
            uri=True,
            autocommit=True,
            check_same_thread=False,
            timeout=0.2,
        )
        with closing(conn.execute("PRAGMA journal_mode")) as cursor:
            if cursor.fetchone() == ("wal",):
                with closing(conn.execute("SELECT 1 FROM sqlite_schema LIMIT 1")) as read:
                    read.fetchall()
                return conn
    except sqlite3.Error, OSError:
        _log.debug("Could not keep the step database open", exc_info=True)
    if conn is not None:
        conn.close()
    return None


type _Opening = asyncio.Task[sqlite3.Connection | None]


async def _close_after_open(opening: _Opening) -> None:
    if (conn := await opening) is not None:
        await asyncio.to_thread(conn.close)


class SessionWalAnchor:
    """One shared open operation per group of overlapping local turns, owned by one loop."""

    def __init__(self, database: str | Path | None = None) -> None:
        self._database = Path(database) if database is not None else None
        self._opening: _Opening | None = None
        self._initialized = False
        self._first_read = asyncio.Lock()
        self._users = 0
        self._closing: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def initial_read(self) -> AsyncGenerator[None]:
        """Serialize first access so discovery and an early turn cannot race WAL setup."""
        if self._initialized or self._database is None:
            yield
            return
        async with self._first_read:
            yield
            self._initialized = True

    @asynccontextmanager
    async def hold(self) -> AsyncGenerator[None]:
        """Keep a cancelled turn from cancelling a shared open or abandoning its result."""
        if self._database is None:
            yield
            return
        if self._opening is None:
            self._opening = asyncio.create_task(asyncio.to_thread(_open_anchor, self._database))
        opening = self._opening
        self._users += 1
        try:
            await asyncio.shield(opening)
            yield
        finally:
            if self._opening is opening:
                self._users -= 1
                if self._users == 0:
                    await self.aclose()

    async def aclose(self) -> None:
        """Detach before yielding, including when a caller abandons a stream on shutdown."""
        if self._opening is not None:
            closing_task = asyncio.create_task(_close_after_open(self._opening))
            self._opening, self._users = None, 0
            self._closing.add(closing_task)
            closing_task.add_done_callback(self._closing.discard)
        if self._closing:
            await asyncio.shield(asyncio.gather(*self._closing))
