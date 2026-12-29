"""Check what linters don't: file size, vague module names and overdue workarounds."""

import re
import sys
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_LINES = {"src": 350, "examples": 350, "tests": 600}
VAGUE_NAMES = {"common", "helper", "helpers", "misc", "util", "utils"}
SHIM_TAG = re.compile(
    r"SHIM\([\w.-]+\): \S.*?^Remove when: review-by: (\d{4}-\d{2}-\d{2})$", re.MULTILINE | re.DOTALL
)


def problems(path: Path, text: str, today: date) -> list[str]:
    """Explain each problem with one file, given its path from the repository root."""
    found: list[str] = []
    limit = MAX_LINES[path.parts[0]]
    if (lines := len(text.splitlines())) > limit:
        found.append(f"{path}: {lines} lines, limit {limit}. Split it by responsibility.")
    if path.parts[0] != "tests" and VAGUE_NAMES & {*path.parent.parts, path.stem}:
        found.append(f"{path}: vague name. Name the module after what it does.")
    if "_shims" in path.parts and path.name != "__init__.py":
        tag = SHIM_TAG.search(text)
        if tag is None:
            found.append(
                f"{path}: say what this works around with 'SHIM(<package>): <reason>' "
                "and when to check again with 'Remove when: review-by: YYYY-MM-DD'."
            )
        elif date.fromisoformat(tag[1]) <= today:
            found.append(f"{path}: review was due {tag[1]}. Remove the shim or renew the date.")
    return found


def main() -> int:
    today = datetime.now(UTC).date()
    files = [path for top in MAX_LINES for path in sorted((ROOT / top).rglob("*.py"))]
    found = [
        problem
        for path in files
        for problem in problems(path.relative_to(ROOT), path.read_text(encoding="utf-8"), today)
    ]
    print("\n".join(found) or f"{len(files)} files checked")
    return int(bool(found) or not files)


if __name__ == "__main__":
    sys.exit(main())
