"""Shared pytest fixtures isolating user-global Py config from the host environment."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
