"""Session and plan databases under `$PY_HOME`, adopted once from an older Py's `.py/` folder."""

import logging
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from py_agent.config.paths import ensure_database_directory
from py_agent.config.settings import PySettings

_log = logging.getLogger(__name__)


def _legacy(settings: PySettings, override: Path | None, name: str) -> Path | None:
    """Older Py kept databases in the project unless `session_db` or `plan_db` chose a path."""
    return None if override is not None else settings.resolved_workspace / ".py" / name


def _tasks(database: Path) -> Path:
    return database.with_name(database.name + ".subagents")


def _adopt(target: Path, legacy: Path | None) -> bool:
    """Copy `legacy` with SQLite's backup API, leaving it as it was, unless `target` exists.

    A read-only connection also reads rows still in a WAL file that an older Py has open. The
    copy is staged under a private name and linked into place, so a concurrent Py that adopts
    first wins and nothing half-copied is ever opened.
    """
    if target.exists() or legacy is None or not legacy.is_file():
        return False
    ensure_database_directory(target)
    staging = target.with_name(f".{target.name}.{os.getpid()}.adopting")
    try:
        with (
            closing(sqlite3.connect(f"{legacy.as_uri()}?mode=ro", uri=True)) as source,
            closing(sqlite3.connect(staging)) as copy,
        ):
            source.backup(copy)
        os.link(staging, target)
    except FileExistsError:
        return False
    except sqlite3.Error as exc:
        msg = f"Cannot copy {legacy} to {target}: {exc}. Move it aside or set its path explicitly."
        raise sqlite3.DatabaseError(msg) from exc
    finally:
        staging.unlink(missing_ok=True)
    _log.warning("Py now keeps %s in %s. %s is unchanged.", target.name, target.parent, legacy)
    return True


def _adopted_sessions(settings: PySettings) -> Path:
    target = settings.resolved_session_db
    legacy = _legacy(settings, settings.session_db, "sessions.db")
    if _adopt(target, legacy) and legacy is not None and _tasks(legacy).is_dir():
        shutil.copytree(_tasks(legacy), _tasks(target), dirs_exist_ok=True)
    return target


def session_database(settings: PySettings) -> Path:
    """Return the session database, first adopting `.py/sessions.db` and its subagent tasks.

    A runtime still creates a missing workspace, as it did when the database lived there.
    """
    settings.resolved_workspace.mkdir(parents=True, exist_ok=True)
    target = _adopted_sessions(settings)
    ensure_database_directory(target)
    return target


def saved_session_database(settings: PySettings) -> Path | None:
    """Return the session database if one was saved, adopting a legacy copy but creating none."""
    target = _adopted_sessions(settings)
    return target if target.is_file() else None


def plan_database(settings: PySettings) -> Path:
    """Return the plan database, first adopting `.py/plans.db`."""
    target = settings.resolved_plan_db
    _adopt(target, _legacy(settings, settings.plan_db, "plans.db"))
    return target
