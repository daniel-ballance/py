"""Bounded literal formatting and attachment-safety stripping for review notes."""

import re
from collections.abc import Sequence

from py_agent.interfaces.tui.review.notes import (
    MAX_HUNK_EXCERPT_LINES,
    MAX_REVIEW_NOTES,
    Anchor,
    ReviewNote,
)

EXCERPT_GUTTER = "│"
REVIEW_HEADER_PREFIX = "Review · "
MAX_EXCERPT_LINE_CHARS = 240
MAX_NOTE_EXCERPT_CHARS = 1200
MAX_COMMENT_CHARS = 1024

_BACKTICK_RUN_RE = re.compile(r"`+")
_BIDI_OVERRIDES = frozenset(
    {
        "\u202a",
        "\u202b",
        "\u202c",
        "\u202d",
        "\u202e",
        "\u2066",
        "\u2067",
        "\u2068",
        "\u2069",
        "\u200e",
        "\u200f",
        "\u061c",
    }
)
_NAMED_CONTROLS = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}
_ASCII_PRINTABLE_MIN = 0x20
_ASCII_DEL = 0x7F


def _escape_char(ch: str) -> str:
    if ch in _NAMED_CONTROLS:
        return _NAMED_CONTROLS[ch]
    code = ord(ch)
    if code < _ASCII_PRINTABLE_MIN or code == _ASCII_DEL:
        return f"\\x{code:02x}"
    if ch in _BIDI_OVERRIDES:
        return f"\\u{code:04x}"
    return ch


def sanitize_visible(text: str) -> str:
    """Escape ANSI escape bytes, control characters, and Unicode bidi overrides."""
    return "".join(_escape_char(ch) for ch in text)


def safe_code_span(path: str) -> str:
    """Wrap a sanitized path in a Markdown code span safe against embedded backticks."""
    clean = sanitize_visible(path)
    runs = _BACKTICK_RUN_RE.findall(clean)
    fence = "`" * (max((len(run) for run in runs), default=0) + 1)
    if clean.startswith("`") or clean.endswith("`"):
        return f"{fence} {clean} {fence}"
    return f"{fence}{clean}{fence}"


def format_location(anchor: Anchor) -> str:
    """Format a line or hunk coordinate label."""
    if anchor.side == "old":
        return f"old line {anchor.old_number} (removed)"
    if anchor.side == "new":
        return f"new line {anchor.new_number}"
    return f"hunk -{anchor.old_number},{anchor.old_count} +{anchor.new_number},{anchor.new_count}"


def _status_suffix(note: ReviewNote) -> str:
    if note.status == "current":
        return ""
    if note.status == "moved" and note.current_anchor is not None:
        orig = format_location(note.original_anchor)
        curr = format_location(note.current_anchor)
        return f" (moved from {orig} to {curr})"
    if note.status == "unavailable":
        return " (unavailable (truncated) on refresh; original location)"
    return f" ({note.status} on refresh; original location)"


def _format_excerpts(anchor: Anchor) -> list[str]:
    rendered: list[str] = []
    used = 0
    clipped = anchor.excerpt_clipped or len(anchor.excerpt_lines) > MAX_HUNK_EXCERPT_LINES
    for raw in anchor.excerpt_lines[:MAX_HUNK_EXCERPT_LINES]:
        clean = sanitize_visible(raw)
        if len(clean) > MAX_EXCERPT_LINE_CHARS:
            clean = clean[: MAX_EXCERPT_LINE_CHARS - 1] + "…"
        sep = 1 if rendered else 0
        remaining = MAX_NOTE_EXCERPT_CHARS - used - sep
        if len(clean) > remaining:
            clean = clean[: max(1, remaining - 1)] + "…"
            rendered.append(f"{EXCERPT_GUTTER} {clean}")
            clipped = True
            break
        rendered.append(f"{EXCERPT_GUTTER} {clean}")
        used += sep + len(clean)
    if clipped:
        rendered.append(f"{EXCERPT_GUTTER} … (clipped)")
    return rendered


def format_note(note: ReviewNote) -> str:
    """Format a single review note with literal guttered excerpts and bounded comment."""
    shown = note.current_anchor or note.original_anchor
    scope = "staged" if note.original_anchor.staged else "unstaged"
    header = (
        f"{REVIEW_HEADER_PREFIX}{scope} · {safe_code_span(shown.display_path)} · "
        f"{format_location(shown)}{_status_suffix(note)}"
    )
    comment = sanitize_visible(note.text.strip()[:MAX_COMMENT_CHARS])
    return "\n".join([header, *_format_excerpts(note.original_anchor), f"Note: {comment}"])


def format_review_block(notes: Sequence[ReviewNote]) -> str:
    """Join formatted review notes into one composer-ready text block."""
    return "\n\n".join(format_note(note) for note in notes)


def strip_review_literal_lines(text: str) -> str:
    """Remove review header and excerpt lines before extracting @file references."""
    return "\n".join(
        line
        for line in text.splitlines()
        if not line.startswith((EXCERPT_GUTTER, REVIEW_HEADER_PREFIX))
    )


__all__ = [
    "EXCERPT_GUTTER",
    "MAX_COMMENT_CHARS",
    "MAX_EXCERPT_LINE_CHARS",
    "MAX_HUNK_EXCERPT_LINES",
    "MAX_NOTE_EXCERPT_CHARS",
    "MAX_REVIEW_NOTES",
    "REVIEW_HEADER_PREFIX",
    "format_location",
    "format_note",
    "format_review_block",
    "safe_code_span",
    "sanitize_visible",
    "strip_review_literal_lines",
]
