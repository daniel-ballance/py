"""Live verification CLI delegating to the modular `verification.live` package."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    runner = importlib.import_module("verification.live.runner")
    return int(runner.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
