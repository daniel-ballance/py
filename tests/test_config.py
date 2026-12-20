"""Unit tests for Py configuration and telemetry opt-in behavior."""

import os
from pathlib import Path

from py_agent.config import PySettings
from py_agent.telemetry import configure_telemetry


def test_default_settings_resolve_workspace_and_session_db(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path)
    assert settings.model == "openai-codex:gpt-6.3-astra"
    assert settings.reasoning_effort == "low"
    assert settings.resolved_workspace == tmp_path.resolve()
    state = settings.resolved_session_db.parent
    assert state.parent == (tmp_path / "py-home" / "sessions").resolve()
    assert settings.resolved_session_db.name == "sessions.db"
    assert settings.resolved_plan_db == state / "plans.db"
    assert settings.telemetry_enabled is False


def test_resolved_skill_dirs_deduplicates_and_preserves_precedence(tmp_path: Path) -> None:
    custom = tmp_path / "custom-skills"
    project_skills = tmp_path / ".py" / "skills"
    settings = PySettings(
        project_trusted=True, workspace=tmp_path, skill_dirs=(custom, project_skills, custom)
    )
    dirs = settings.resolved_skill_dirs
    assert dirs[0] == custom.resolve()
    assert dirs[1] == project_skills.resolve()
    assert len(dirs) == len(set(dirs))


def test_telemetry_disabled_sets_no_banner_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PYDANTIC_AI_NO_BANNER", raising=False)
    settings = PySettings(workspace=tmp_path, telemetry_enabled=False)
    enabled = configure_telemetry(settings)
    assert enabled is False
    assert os.environ.get("PYDANTIC_AI_NO_BANNER") == "1"
