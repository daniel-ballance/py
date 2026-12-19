"""Bounded path discovery and explicit text attachments under a workspace root."""

import os
import re
from collections.abc import Sequence
from html import escape
from itertools import islice
from pathlib import Path

from py_agent.protocol.models import MAX_REFERENCE_PATH, MAX_REFERENCES

IGNORED_DIRS: frozenset[str] = frozenset(
    (
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".py",
        "dist",
        "build",
        "artifacts",
        "mutants",
    )
)

DEFAULT_SCAN_LIMIT = 2000
DEFAULT_MAX_FILE_BYTES = 24_000
DEFAULT_MAX_TOTAL_BYTES = 64_000

_AT_REF_RE = re.compile(r"(?:^|\s)@([^\s]+)")
_TRAILING_PUNCTUATION = ".,;:!?)]}"
_UTF8_TRIM_LIMIT = 4


def scan_workspace_files(workspace: Path, *, limit: int = DEFAULT_SCAN_LIMIT) -> list[str]:
    """Walk workspace pruning ignored directories and return sorted POSIX relative paths."""
    if limit <= 0 or not workspace.is_dir():
        return []
    root = workspace.resolve()
    results: list[str] = []
    for current_dir, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in IGNORED_DIRS)
        rel_dir = Path(current_dir).relative_to(root)
        prefix = "" if rel_dir == Path() else f"{rel_dir.as_posix()}/"
        for filename in sorted(filenames):
            if (Path(current_dir) / filename).is_symlink():
                continue
            results.append(f"{prefix}{filename}")
            if len(results) >= limit:
                return sorted(results)
    return sorted(results)


def complete_path_token(workspace: Path, token: str) -> list[str]:
    """Complete filesystem paths relative to workspace, appending '/' to directories."""
    if not token or Path(token).is_absolute() or ".." in Path(token).parts:
        return []
    raw_dir, slash, prefix = token.rpartition("/")
    try:
        root = workspace.resolve()
        directory = (root / raw_dir).resolve()
        if not directory.is_relative_to(root):
            return []
        matches = (
            f"{raw_dir}{slash}{entry.name}{'/' if entry.is_dir() else ''}"
            for entry in directory.iterdir()
            if entry.name not in IGNORED_DIRS
            and entry.name.startswith(prefix)
            and entry.resolve().is_relative_to(root)
        )
        return sorted(islice(matches, DEFAULT_SCAN_LIMIT))
    except OSError, ValueError:
        return []


def workspace_paths(workspace: Path, token: str | None = None) -> list[str]:
    """Scan the project for fuzzy search, or complete one path against the live directory."""
    return (
        scan_workspace_files(workspace) if token is None else complete_path_token(workspace, token)
    )


def referenced_paths(prompt: str) -> tuple[str, ...]:
    """Extract references only from text the user submitted, before adding other context."""
    paths = (m[1] for m in _AT_REF_RE.finditer(prompt) if len(m[1]) <= MAX_REFERENCE_PATH)
    return tuple(dict.fromkeys(islice(paths, MAX_REFERENCES)))


def _resolve_workspace_file(root: Path, raw_token: str) -> tuple[Path, str] | None:
    candidates = [raw_token]
    stripped = raw_token.rstrip(_TRAILING_PUNCTUATION)
    if len(stripped) > 0 and stripped != raw_token:
        candidates.append(stripped)
    for candidate in candidates:
        rel_candidate = Path(candidate)
        if len(candidate) == 0 or rel_candidate.is_absolute() or ".." in rel_candidate.parts:
            continue
        try:
            resolved = (root / rel_candidate).resolve()
        except OSError, ValueError:
            continue
        if resolved.is_relative_to(root) and resolved.is_file():
            return (resolved, resolved.relative_to(root).as_posix())
    return None


def _decode_utf8_chunk(raw: bytes, *, truncated: bool) -> str | None:
    if b"\x00" in raw:
        return None
    trims = range(_UTF8_TRIM_LIMIT) if truncated else (0,)
    for trim in trims:
        end = len(raw) - trim
        if end < 0:
            break
        try:
            return raw[:end].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return None


def _read_bounded_text(path: Path, allowed_bytes: int) -> tuple[str, int] | None:
    try:
        with path.open("rb") as handle:
            raw = handle.read(allowed_bytes + 1)
    except OSError:
        return None
    truncated = len(raw) > allowed_bytes
    chunk = raw[:allowed_bytes] if truncated else raw
    if (decoded := _decode_utf8_chunk(chunk, truncated=truncated)) is None:
        return None
    body = decoded.rstrip("\n")
    if truncated:
        body = f"{body}\n... (truncated)" if len(body) > 0 else "... (truncated)"
    return (body, len(chunk))


def expand_at_file_references(
    prompt: str,
    workspace: Path,
    *,
    references: Sequence[str] | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
) -> str:
    """Append bounded <referenced_file> blocks for valid in-workspace @path mentions."""
    if not workspace.is_dir() or max_file_bytes <= 0 or max_total_bytes <= 0:
        return prompt
    root = workspace.resolve()
    seen: set[str] = set()
    blocks: list[str] = []
    remaining = max_total_bytes
    for token in referenced_paths(prompt) if references is None else references:
        if remaining <= 0:
            break
        resolved_pair = _resolve_workspace_file(root, token)
        if resolved_pair is None:
            continue
        target, rel_path = resolved_pair
        if rel_path in seen:
            continue
        loaded = _read_bounded_text(target, min(max_file_bytes, remaining))
        if loaded is None:
            continue
        body, consumed = loaded
        seen.add(rel_path)
        remaining -= consumed
        blocks.append(f'<referenced_file path="{escape(rel_path)}">\n{body}\n</referenced_file>')
    return prompt if len(blocks) == 0 else f"{prompt}\n\n" + "\n\n".join(blocks)
