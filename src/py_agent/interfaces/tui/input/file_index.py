"""TUI completion and explicit path selection. Only the runtime reads attachments."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from py_agent.interfaces.tui.input.clipboard import PastedImage
from py_agent.interfaces.tui.review.format import strip_review_literal_lines
from py_agent.plugins.workspace_files import complete_path_token, referenced_paths
from py_agent.protocol import RuntimeCatalog, SessionWorkspace

DEFAULT_FUZZY_LIMIT = 8


@dataclass(frozen=True, slots=True)
class FilePrompt:
    text: str
    references: tuple[str, ...]
    images: tuple[PastedImage, ...] = ()

    def __str__(self) -> str:
        return self.text


type TurnPrompt = str | FilePrompt


def prompt_images(prompt: TurnPrompt) -> tuple[PastedImage, ...]:
    return prompt.images if isinstance(prompt, FilePrompt) else ()


def attach_paths(typed: str, prompt: str, images: tuple[PastedImage, ...] = ()) -> TurnPrompt:
    paths = referenced_paths(strip_review_literal_lines(typed))
    return FilePrompt(prompt, paths, images) if paths or images else prompt


async def runtime_paths(catalog: RuntimeCatalog, token: str | None = None) -> list[str]:
    """Missing workspace support must never silently consult the client filesystem."""
    if isinstance(catalog, SessionWorkspace):
        try:
            return await catalog.workspace_paths(token)
        except ValueError, RuntimeError, OSError:
            return []
    return []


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


def _shared_prefix(values: Sequence[str]) -> str:
    prefix = values[0]
    for item in values[1:]:
        idx = next((i for i, (a, b) in enumerate(zip(prefix, item, strict=False)) if a != b), None)
        prefix = prefix[: min(len(prefix), len(item))] if idx is None else prefix[:idx]
    return prefix


async def complete_path_in_text(
    workspace: Path | RuntimeCatalog | None, text: str, cursor_offset: int
) -> tuple[str, int] | None:
    """Apply Tab path completion to the token around cursor_offset, returning (text, cursor)."""
    if len(text) == 0:
        return None
    start, end = _token_bounds(text, cursor_offset)
    token = text[start:end]
    if not token or workspace is None:
        return None
    matches = (
        await asyncio.to_thread(complete_path_token, workspace, token)
        if isinstance(workspace, Path)
        else await runtime_paths(workspace, token)
    )
    if len(matches) == 0:
        return None
    replacement = matches[0] if len(matches) == 1 else _shared_prefix(matches)
    if len(replacement) <= len(token):
        return None
    return (f"{text[:start]}{replacement}{text[end:]}", start + len(replacement))


def offset_to_location(text: str, offset: int) -> tuple[int, int]:
    """Convert a character offset in text into a (row, column) TextArea location."""
    lines = text[:offset].split("\n")
    return len(lines) - 1, len(lines[-1])


def location_to_offset(text: str, location: tuple[int, int]) -> int:
    """Convert a (row, column) TextArea location into a clamped character offset."""
    lines = text.split("\n")
    row = max(0, min(location[0], len(lines) - 1))
    return sum(len(line) + 1 for line in lines[:row]) + min(location[1], len(lines[row]))
