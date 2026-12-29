"""The project's own check scripts must catch what they claim to."""

from collections.abc import Callable
from datetime import date
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

TODAY = date(2027, 1, 1)
SHIM = Path("src/py_agent/_shims/textual/keys.py")
TAG = '"""SHIM(textual): Escape is slow.\n\nRemove when: review-by: {}\n"""\n'


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], ModuleType]:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module


@pytest.mark.parametrize(
    ("path", "text", "expected"),
    [
        (Path("src/py_agent/core.py"), "x = 1\n" * 350, None),
        (Path("src/py_agent/core.py"), "x = 1\n" * 351, "351 lines, limit 350"),
        (Path("tests/test_core.py"), "x = 1\n" * 601, "601 lines, limit 600"),
        (Path("src/py_agent/utils/money.py"), "", "vague name"),
        (Path("src/py_agent/helpers.py"), "", "vague name"),
        (SHIM, TAG.format("2027-06-01"), None),
        (SHIM, TAG.format("2027-01-01"), "review was due 2027-01-01"),
        (SHIM, '"""Escape is slow."""\n', "say what this works around"),
        (SHIM.with_name("__init__.py"), "", None),
    ],
)
def test_file_problems(
    load: Callable[[str], ModuleType], path: Path, text: str, expected: str | None
) -> None:
    checks = load("check_files")
    found = checks.problems(path, text, TODAY)
    if expected is None:
        assert found == []
    else:
        assert len(found) == 1
        assert expected in found[0]


def test_skipped_tests_fail_the_gate(load: Callable[[str], ModuleType]) -> None:
    check = load("check")
    check.require_no_skips('<testcase name="a"/>')
    with pytest.raises(SystemExit, match="1 skipped"):
        check.require_no_skips('<testcase name="a"><skipped message="later"/></testcase>')


@pytest.mark.parametrize(
    ("outcomes", "expected"),
    [
        (["killed"] * 9 + ["survived"], None),
        (["killed"] * 8 + ["survived"] * 2, "must catch 90%"),
        (["killed"] * 20 + ["timeout"], "No clear result"),
        (["killed"] * 20 + ["no tests"], "No clear result"),
        ([], "No clear result"),
    ],
)
def test_mutation_score(
    load: Callable[[str], ModuleType], outcomes: list[str], expected: str | None
) -> None:
    mutate = load("mutate")
    named = {str(number): outcome for number, outcome in enumerate(outcomes)}
    if expected is None:
        mutate.require_score(named)
    else:
        with pytest.raises(SystemExit, match=expected):
            mutate.require_score(named)
