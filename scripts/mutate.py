"""Break the named decisions on purpose and require the tests to notice at least 90% of the time.

Functions a branch adds to an already mutated file are selected automatically, so extracting a
helper out of a named decision cannot drop it from the gate.
"""

import ast
import fnmatch
import os
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_SCORE = 0.90

TARGETS = (
    "py_agent.protocol.lifecycle.*",
    "py_agent.plugins.workspace_files.x__resolve_workspace_file__mutmut_*",
    "py_agent.config.loader.x__merge_config_layers__mutmut_*",
    "py_agent.config.loader.x__merge_nested_tables__mutmut_*",
    "py_agent.plugins.builtin.background_compaction_runner.x__canonical__mutmut_*",
    "py_agent.plugins.builtin.background_compaction_runner.x__prefix_cut__mutmut_*",
    "py_agent.plugins.builtin.background_compaction_runner.*_Prepared*splice__mutmut_*",
    "py_agent.plugins.builtin.permissions_policy.*Policy*resolve__mutmut_*",
)


def function_globs(source: str, module: str) -> set[str]:
    """Name each top-level function and method the way mutmut names its mutants."""
    found: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found.add(f"{module}.x_{node.name}__mutmut_*")
        elif isinstance(node, ast.ClassDef):
            found.update(
                f"{module}.xǁ{node.name}ǁ{item.name}__mutmut_*"
                for item in node.body
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
            )
    return found


def added_targets(base: str) -> tuple[str, ...]:
    """Select functions in mutated files that `base` does not have and no target names."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    added: set[str] = set()
    for path in config["tool"]["mutmut"]["only_mutate"]:
        module = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
        before = subprocess.run(
            ["git", "show", f"{base}:{path}"], cwd=ROOT, capture_output=True, text=True, check=False
        )
        old = function_globs(before.stdout, module) if before.returncode == 0 else set()
        added |= function_globs((ROOT / path).read_text(encoding="utf-8"), module) - old
    return tuple(
        sorted(
            glob
            for glob in added
            if not any(fnmatch.fnmatchcase(glob, target) for target in TARGETS)
        )
    )


def require_score(outcomes: dict[str, str]) -> None:
    """Accept only killed and survived mutants, and enough of the first."""
    counts = Counter(outcomes.values())
    clear = {"killed", "survived"}
    unclear = {name: result for name, result in outcomes.items() if result not in clear}
    survived = sorted(name for name, result in outcomes.items() if result == "survived")
    print(f"{counts['killed']} caught, {counts['survived']} missed", *survived, sep="\n  ")
    if unclear or not outcomes:
        msg = f"No clear result for: {unclear or 'any mutant'}"
        raise SystemExit(msg)
    if counts["killed"] < MIN_SCORE * len(outcomes):
        msg = f"Tests must catch {MIN_SCORE:.0%} of the changes. Add assertions for those above."
        raise SystemExit(msg)


def main() -> None:
    command = [sys.executable, "-m", "mutmut"]
    base = os.environ.get("CHECK_BASE", "origin/main")
    subprocess.run(["git", "rev-parse", "--verify", f"{base}^{{commit}}"], cwd=ROOT, check=True)
    added = added_targets(base)
    subprocess.run([*command, "run", "--max-children", "1", *TARGETS, *added], check=True)
    raw = subprocess.check_output([*command, "results", "--all", "true"], text=True)
    rows = (row.partition(":") for row in raw.splitlines())
    results = {name.strip(): result.strip() for name, _, result in rows}
    selected: dict[str, str] = {}
    for target in (*TARGETS, *added):
        matches = {k: v for k, v in results.items() if fnmatch.fnmatchcase(k, target)}
        if not matches and target in TARGETS:
            msg = f"No mutations found for {target}"
            raise ValueError(msg)
        selected |= matches
    require_score(selected)


if __name__ == "__main__":
    main()
