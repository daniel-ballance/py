"""The mutation gate must follow code that moves out of a named decision."""

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import mutate

_BEFORE = "class Prepared:\n    def splice(self): ...\n"
_AFTER = "def _prefix_cut(): ...\n\n\nclass Prepared:\n    def splice(self): ...\n"


def test_functions_added_to_a_mutated_file_join_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src/pkg/runner.py"
    source.parent.mkdir(parents=True)
    source.write_text(_BEFORE, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[tool.mutmut]\nonly_mutate = ["src/pkg/runner.py"]\n', encoding="utf-8"
    )
    git = shutil.which("git")
    assert git is not None
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    for command in (("init", "-q"), ("add", "."), (*identity, "commit", "-qm", "base")):
        subprocess.run([git, *command], cwd=tmp_path, check=True)
    monkeypatch.setattr(mutate, "ROOT", tmp_path)
    monkeypatch.setattr(mutate, "TARGETS", ("pkg.runner.*Prepared*splice__mutmut_*",))

    assert mutate.added_targets("HEAD") == ()
    source.write_text(_AFTER, encoding="utf-8")
    assert mutate.added_targets("HEAD") == ("pkg.runner.x__prefix_cut__mutmut_*",)
