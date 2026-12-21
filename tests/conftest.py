"""Shared pytest fixtures isolating global `~/.py`, XDG, and Codex config from the host."""

import json
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "py-home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.setenv("PY_OFFLINE_MODELS", "1")


@pytest.fixture
def signed_in_codex(tmp_path: Path) -> Path:
    """Write synthetic Codex sign-in credentials inside the isolated CODEX_HOME."""
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir(parents=True, exist_ok=True)
    auth_path = codex_home / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "test-access",
                    "refresh_token": "test-refresh",
                    "account_id": "test-account",
                }
            }
        ),
        encoding="utf-8",
    )
    return auth_path
