"""Sessions and plans live under `$PY_HOME`, per workspace, adopted once from an older `.py/`."""

import hashlib
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.planning import PlanItem, SqlitePlanStore

from py_agent.config import PySettings, load_settings
from py_agent.config import state as state_mod
from py_agent.config.paths import workspace_state_dir
from py_agent.config.state import plan_database, session_database
from py_agent.core.session import LocalRuntime, list_persisted_sessions_readonly
from py_agent.protocol import RunRequest

_PLAN = [PlanItem(id="ship", content="ship it")]


async def _turn(settings: PySettings, thread: str) -> None:
    quiet = settings.model_copy(update={"enabled_plugins": ()})
    async with LocalRuntime(quiet, model=TestModel(call_tools=[])) as runtime:
        async for _ in runtime.run_stream(RunRequest(thread_id=thread, prompt="hi")):
            pass


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def _legacy_project(tmp_path: Path) -> tuple[Path, PySettings]:
    """Write `.py/sessions.db`, `.py/plans.db` and subagent tasks as an older Py did."""
    workspace = tmp_path / "project"
    legacy = workspace / ".py"
    old = PySettings(
        workspace=workspace, session_db=legacy / "sessions.db", plan_db=legacy / "plans.db"
    )
    await _turn(old, "before-upgrade")
    await SqlitePlanStore(str(legacy / "plans.db"), session="before-upgrade").set_items(_PLAN)
    (legacy / "sessions.db.subagents").mkdir()
    (legacy / "sessions.db.subagents" / "task.json").write_text("{}")
    return legacy, PySettings(workspace=workspace)


def test_each_workspace_gets_a_readable_folder_under_py_home(tmp_path: Path) -> None:
    home = (tmp_path / "py-home" / "sessions").resolve()
    long = tmp_path / ("x" * 30) / "very-long-project-name-for-a-slug"
    folders = [workspace_state_dir(path) for path in (tmp_path / "a", tmp_path / "b", long)]
    assert {folder.parent for folder in folders} == {home}
    assert len({folder.name for folder in folders}) == 3
    assert folders[0].name.split("-")[-2] == "a"
    assert folders[2].name.startswith("very-long-project-name-for-a-slug-")
    assert workspace_state_dir(Path("/")).name.startswith("root-")
    assert workspace_state_dir(tmp_path / "a" / ".." / "a") == folders[0]


async def test_sessions_stay_out_of_the_project_and_resume_lists_only_this_workspace(
    tmp_path: Path,
) -> None:
    first, second = (PySettings(workspace=tmp_path / name / "new") for name in ("first", "second"))
    for settings, thread in ((first, "one"), (second, "two")):
        await _turn(settings, thread)
        assert list(settings.workspace.iterdir()) == []
        assert settings.resolved_session_db.is_file()
    assert [s.thread_id for s in await list_persisted_sessions_readonly(first)] == ["one"]
    assert [s.thread_id for s in await list_persisted_sessions_readonly(second)] == ["two"]
    assert await list_persisted_sessions_readonly(PySettings(workspace=tmp_path)) == []


async def test_legacy_databases_are_copied_once_and_left_unchanged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    legacy, settings = await _legacy_project(tmp_path)
    before = {name: _digest(legacy / name) for name in ("sessions.db", "plans.db")}
    with caplog.at_level(logging.WARNING, logger="py_agent.config.state"):
        listed = await list_persisted_sessions_readonly(settings)
        await _turn(settings, "after-upgrade")
        plans = plan_database(settings)
        assert plan_database(settings) == plans
    assert [s.thread_id for s in listed] == ["before-upgrade"]
    names = {s.thread_id for s in await list_persisted_sessions_readonly(settings)}
    assert names == {"before-upgrade", "after-upgrade"}
    assert await SqlitePlanStore(str(plans), session="before-upgrade").get_items() == _PLAN
    folder = settings.resolved_session_db.parent
    assert (folder / "sessions.db.subagents" / "task.json").read_text() == "{}"
    assert sorted(path.name for path in folder.iterdir() if "adopting" in path.name) == []
    assert {name: _digest(legacy / name) for name in before} == before
    assert [r.getMessage().split(" in ")[0] for r in caplog.records] == [
        "Py now keeps sessions.db",
        "Py now keeps plans.db",
    ]
    assert str(folder) in caplog.records[0].getMessage()


async def test_wal_database_still_open_in_an_older_py_is_copied_whole(tmp_path: Path) -> None:
    legacy = tmp_path / ".py" / "sessions.db"
    legacy.parent.mkdir()
    with closing(sqlite3.connect(legacy)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE rows(n)")
        writer.executemany("INSERT INTO rows VALUES (?)", [(n,) for n in range(50)])
        writer.commit()
        assert legacy.with_name("sessions.db-wal").stat().st_size > 0
        before = _digest(legacy)
        adopted = session_database(PySettings(workspace=tmp_path))
        assert _digest(legacy) == before
    with closing(sqlite3.connect(adopted)) as copy:
        assert copy.execute("SELECT COUNT(*) FROM rows").fetchone() == (50,)


def test_explicit_database_paths_skip_adoption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = tmp_path / ".py"
    legacy.mkdir()
    for name in ("sessions.db", "plans.db"):
        with closing(sqlite3.connect(legacy / name)) as db:
            db.execute("CREATE TABLE marker(n)")
    monkeypatch.setenv("PY_SESSION_DB", str(tmp_path / "chosen" / "sessions.db"))
    chosen = {"plan_db": tmp_path / "chosen" / "plans.db"}
    settings = load_settings(workspace=tmp_path, cli_overrides=chosen, project_trusted=False)
    assert session_database(settings) == tmp_path / "chosen" / "sessions.db"
    assert plan_database(settings) == tmp_path / "chosen" / "plans.db"
    assert list((tmp_path / "chosen").iterdir()) == []
    assert not (tmp_path / "py-home" / "sessions").exists()


def test_unreadable_legacy_database_names_the_fix(tmp_path: Path) -> None:
    (tmp_path / ".py").mkdir()
    (tmp_path / ".py" / "plans.db").write_text("not a database")
    settings = PySettings(workspace=tmp_path)
    with pytest.raises(sqlite3.DatabaseError, match="Move it aside"):
        plan_database(settings)
    assert list(settings.resolved_plan_db.parent.iterdir()) == []


def test_a_concurrent_adoption_wins_without_a_second_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / ".py").mkdir()
    with closing(sqlite3.connect(tmp_path / ".py" / "plans.db")) as db:
        db.execute("CREATE TABLE marker(n)")
    settings = PySettings(workspace=tmp_path)

    def adopted_elsewhere(source: Path, target: Path) -> None:
        raise FileExistsError(target)

    monkeypatch.setattr(state_mod.os, "link", adopted_elsewhere)
    with caplog.at_level(logging.WARNING, logger="py_agent.config.state"):
        assert plan_database(settings) == settings.resolved_plan_db
    assert list(settings.resolved_plan_db.parent.iterdir()) == []
    assert not caplog.records
