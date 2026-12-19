"""Workspace file scanning, fuzzy filtering, Tab path completion, and @file reference expansion."""

import os
import re
from collections.abc import Sequence
from pathlib import Path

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
DEFAULT_FUZZY_LIMIT = 8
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
            results.append(f"{prefix}{filename}")
            if len(results) >= limit:
                return sorted(results)
    return sorted(results)


def _subsequence_span(haystack: str, needle: str) -> int | None:
    first_idx = -1
    pos = 0
    for char in needle:
        found = haystack.find(char, pos)
        if found < 0:
            return None
        if first_idx < 0:
            first_idx = found
        pos = found + 1
    return pos - first_idx


def _score_path(path: str, needle: str) -> tuple[int, int, int, int, str] | None:
    lower = path.lower()
    base = lower.rsplit("/", maxsplit=1)[-1]
    checks = (
        (lower == needle, 0, 0),
        (base == needle, 1, 0),
        (base.startswith(needle), 2, 0),
        (lower.startswith(needle), 3, 0),
        ((idx := base.find(needle)) >= 0, 4, idx),
        ((pidx := lower.find(needle)) >= 0, 5, pidx),
    )
    for matched, tier, secondary in checks:
        if matched:
            return (tier, secondary, len(base), len(path), path)
    if (base_span := _subsequence_span(base, needle)) is not None:
        return (6, base_span, len(base), len(path), path)
    if (path_span := _subsequence_span(lower, needle)) is not None:
        return (7, path_span, len(base), len(path), path)
    return None


def fuzzy_filter_paths(
    paths: Sequence[str], query: str, *, limit: int = DEFAULT_FUZZY_LIMIT
) -> list[str]:
    """Filter and rank workspace paths by exact, prefix, basename, substring, and subsequence."""
    if limit <= 0:
        return []
    needle = query.strip().lower()
    if len(needle) == 0:
        return list(paths[:limit])
    scored = [(s, p) for p in paths if (s := _score_path(p, needle)) is not None]
    scored.sort(key=lambda item: item[0])
    return [path for _score, path in scored[:limit]]


def _token_bounds(text: str, cursor_offset: int) -> tuple[int, int]:
    pos = max(0, min(cursor_offset, len(text)))
    start = pos
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    end = pos
    while end < len(text) and not text[end].isspace():
        end += 1
    return (start, end)


def extract_at_token(text: str, cursor_offset: int) -> tuple[int, int, str] | None:
    """Return (start, end, query) for an active @token at or immediately before cursor_offset."""
    start, end = _token_bounds(text, cursor_offset)
    if start == end or text[start] != "@":
        return None
    return (start, end, text[start + 1 : end])


def complete_path_token(workspace: Path, token: str) -> list[str]:
    """Complete filesystem paths relative to workspace, appending '/' to directories."""
    if len(token) == 0 or not workspace.is_dir() or Path(token).is_absolute():
        return []
    root = workspace.resolve()
    if "/" in token:
        raw_dir, name_prefix = token.rsplit("/", maxsplit=1)
        search_dir = (root / raw_dir).resolve()
        display_prefix = f"{raw_dir}/" if len(raw_dir) > 0 else ""
    else:
        search_dir, name_prefix, display_prefix = root, token, ""
    if not search_dir.is_relative_to(root) or not search_dir.is_dir():
        return []
    try:
        entries = list(search_dir.iterdir())
    except OSError:
        return []
    return sorted(
        f"{display_prefix}{entry.name}{'/' if entry.is_dir() else ''}"
        for entry in entries
        if entry.name not in IGNORED_DIRS
        and entry.name.startswith(name_prefix)
        and entry.resolve().is_relative_to(root)
    )


def _shared_prefix(values: Sequence[str]) -> str:
    prefix = values[0]
    for item in values[1:]:
        idx = next((i for i, (a, b) in enumerate(zip(prefix, item, strict=False)) if a != b), None)
        prefix = prefix[: min(len(prefix), len(item))] if idx is None else prefix[:idx]
    return prefix


def complete_path_in_text(workspace: Path, text: str, cursor_offset: int) -> tuple[str, int] | None:
    """Apply Tab path completion to the token around cursor_offset, returning (text, cursor)."""
    if len(text) == 0:
        return None
    start, end = _token_bounds(text, cursor_offset)
    token = text[start:end]
    matches = complete_path_token(workspace, token)
    if len(matches) == 0:
        return None
    replacement = matches[0] if len(matches) == 1 else _shared_prefix(matches)
    if len(replacement) <= len(token):
        return None
    return (f"{text[:start]}{replacement}{text[end:]}", start + len(replacement))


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
        except OSError:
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
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
) -> str:
    """Append bounded <referenced_file> blocks for valid in-workspace @path mentions."""
    if "@" not in prompt or not workspace.is_dir() or max_file_bytes <= 0 or max_total_bytes <= 0:
        return prompt
    root = workspace.resolve()
    seen: set[str] = set()
    blocks: list[str] = []
    remaining = max_total_bytes
    for match in _AT_REF_RE.finditer(prompt):
        if remaining <= 0:
            break
        resolved_pair = _resolve_workspace_file(root, match.group(1))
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
        blocks.append(f'<referenced_file path="{rel_path}">\n{body}\n</referenced_file>')
    return prompt if len(blocks) == 0 else f"{prompt}\n\n" + "\n\n".join(blocks)


def offset_to_location(text: str, offset: int) -> tuple[int, int]:
    """Convert a character offset in text into a (row, column) TextArea location."""
    lines = text[:offset].split("\n")
    return len(lines) - 1, len(lines[-1])


def location_to_offset(text: str, location: tuple[int, int]) -> int:
    """Convert a (row, column) TextArea location into a clamped character offset."""
    lines = text.split("\n")
    row = max(0, min(location[0], len(lines) - 1))
    return sum(len(line) + 1 for line in lines[:row]) + min(location[1], len(lines[row]))
