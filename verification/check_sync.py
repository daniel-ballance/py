"""Detect spec-to-code drift between formal models and tracked src/ files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "verification" / "manifest.json"


class SyncResult(TypedDict, total=False):
    """Structured sync status for one formally tracked area."""

    area: str
    status: str
    error: str
    covered_count: int
    missing: list[str]
    changed: list[str]
    commands: list[str]


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sync(root: Path = ROOT) -> tuple[bool, list[SyncResult]]:
    """Compare recorded file SHA-256 digests in verification/manifest.json against src/."""
    manifest_file = root / "verification" / "manifest.json"
    if not manifest_file.is_file():
        return False, [{"area": "<manifest>", "status": "error", "error": "Missing manifest.json"}]

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    areas = manifest.get("areas", [])
    if not isinstance(areas, list) or len(areas) == 0:
        return False, [{"area": "<manifest>", "status": "error", "error": "Empty areas list"}]

    results: list[SyncResult] = []
    all_ok = True
    for area in areas:
        name = str(area.get("name", "<unnamed>"))
        covered: dict[str, str] = area.get("covered_sha256", {})
        commands: list[str] = area.get("commands", [])
        if len(covered) == 0:
            all_ok = False
            results.append({"area": name, "status": "error", "error": "No covered_sha256 entries"})
            continue

        drifted: list[str] = []
        missing: list[str] = []
        for rel, expected_hash in sorted(covered.items()):
            target = root / rel
            if not target.is_file():
                missing.append(rel)
            elif sha256_file(target) != expected_hash:
                drifted.append(rel)

        if len(missing) > 0:
            all_ok = False
            results.append({"area": name, "status": "error", "missing": missing})
        elif len(drifted) > 0:
            all_ok = False
            results.append(
                {
                    "area": name,
                    "status": "drifted",
                    "changed": drifted,
                    "commands": commands,
                }
            )
        else:
            results.append(
                {
                    "area": name,
                    "status": "in_sync",
                    "covered_count": len(covered),
                }
            )
    return all_ok, results


def update_manifest_hashes(root: Path = ROOT) -> None:
    """Refresh recorded SHA-256 digests after reconciling formal models."""
    manifest_file = root / "verification" / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    for area in manifest.get("areas", []):
        covered: dict[str, str] = area.get("covered_sha256", {})
        for rel in list(covered):
            covered[rel] = sha256_file(root / rel)
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    """CLI entrypoint returning 0 if in sync, 1 if drifted/error."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()

    if args.update:
        update_manifest_hashes(ROOT)
        print("Updated verification/manifest.json SHA-256 digests.")
        return 0

    in_sync, results = check_sync(ROOT)
    if args.as_json:
        print(json.dumps({"in_sync": in_sync, "results": results}, indent=2))
    else:
        for item in results:
            status = str(item["status"]).upper()
            area = str(item["area"])
            if status == "IN_SYNC":
                print(f"[IN SYNC] {area} ({item.get('covered_count', 0)} covered files)")
            elif status == "DRIFTED":
                changed = ", ".join(item.get("changed", []))
                print(f"[DRIFTED] {area}: {changed}")
                for cmd in item.get("commands", []):
                    print(f"          verify: {cmd}")
            else:
                print(f"[ERROR  ] {area}: {item}")
        if not in_sync:
            print(
                "\nReconcile TLA+/proof models with the changed source files, re-run formal "
                "checks, then run `uv run --locked python verification/check_sync.py --update`."
            )
    return 0 if in_sync else 1


if __name__ == "__main__":
    raise SystemExit(main())
