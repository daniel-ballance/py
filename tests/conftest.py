"""Shared pytest fixtures isolating global `~/.py` and XDG config from the host environment."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "py-home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("PY_OFFLINE_MODELS", "1")
