"""Unit tests for Py configuration and telemetry opt-in behavior."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from py_agent.config import PySettings
from py_agent.telemetry import TelemetryUnavailableError, configure_telemetry, setup
from py_agent.telemetry.setup import INSTALL_HINT


def _without_logfire() -> dict[str, str]:
    """Model an install without Logfire: it has no Logfire plugin for Pydantic to load either."""
    return {**os.environ, "PYDANTIC_DISABLE_PLUGINS": "1"}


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


def test_telemetry_without_logfire_fails_with_the_install_hint_and_no_traceback(
    tmp_path: Path,
) -> None:
    script = (
        "import sys\n"
        "sys.modules['logfire'] = None\n"
        "from py_agent.bootstrap.cli import main\n"
        f"code = main(['--telemetry', '--sessions', '-w', {str(tmp_path)!r}])\n"
        "assert 'logfire' not in sys.modules or sys.modules['logfire'] is None\n"
        "raise SystemExit(code)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=_without_logfire(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == f"Error: {INSTALL_HINT}\n"


@pytest.mark.parametrize(
    ("missing", "raised"),
    [("logfire", TelemetryUnavailableError), ("opentelemetry.sdk", ModuleNotFoundError)],
)
def test_only_a_missing_logfire_becomes_the_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str, raised: type[Exception]
) -> None:
    def configure(**_options: object) -> None:
        raise ModuleNotFoundError(name=missing)

    monkeypatch.setattr(setup, "logfire", SimpleNamespace(configure=configure))
    with pytest.raises(raised) as failure:
        configure_telemetry(PySettings(workspace=tmp_path, telemetry_enabled=True))
    assert (str(failure.value) == INSTALL_HINT) is (missing == "logfire")


def test_telemetry_disabled_never_needs_logfire(tmp_path: Path) -> None:
    script = (
        "import sys\n"
        "sys.modules['logfire'] = None\n"
        "from pathlib import Path\n"
        "from py_agent.config import PySettings\n"
        "from py_agent.telemetry import configure_telemetry\n"
        f"assert configure_telemetry(PySettings(workspace=Path({str(tmp_path)!r}))) is False\n"
    )
    subprocess.run([sys.executable, "-c", script], env=_without_logfire(), check=True, timeout=60)


def test_telemetry_disabled_sets_no_banner_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PYDANTIC_AI_NO_BANNER", raising=False)
    settings = PySettings(workspace=tmp_path, telemetry_enabled=False)
    enabled = configure_telemetry(settings)
    assert enabled is False
    assert os.environ.get("PYDANTIC_AI_NO_BANNER") == "1"
