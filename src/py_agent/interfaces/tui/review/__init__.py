"""Interactive unified diff review parser, notes, formatting, and Textual modal."""

from py_agent.interfaces.tui.review.format import (
    EXCERPT_GUTTER,
    MAX_COMMENT_CHARS,
    MAX_EXCERPT_LINE_CHARS,
    MAX_HUNK_EXCERPT_LINES,
    MAX_NOTE_EXCERPT_CHARS,
    MAX_REVIEW_NOTES,
    REVIEW_HEADER_PREFIX,
    format_location,
    format_note,
    format_review_block,
    safe_code_span,
    sanitize_visible,
    strip_review_literal_lines,
)
from py_agent.interfaces.tui.review.modal import DiffReview
from py_agent.interfaces.tui.review.notes import (
    Anchor,
    ReviewNote,
    ReviewNotes,
    compute_hunk_digest,
    make_hunk_anchor,
    make_line_anchor,
)
from py_agent.interfaces.tui.review.patch import (
    TRUNCATION_SENTINEL,
    Hunk,
    Patch,
    PatchFile,
    PatchRow,
    parse_patch,
)

__all__ = [
    "EXCERPT_GUTTER",
    "MAX_COMMENT_CHARS",
    "MAX_EXCERPT_LINE_CHARS",
    "MAX_HUNK_EXCERPT_LINES",
    "MAX_NOTE_EXCERPT_CHARS",
    "MAX_REVIEW_NOTES",
    "REVIEW_HEADER_PREFIX",
    "TRUNCATION_SENTINEL",
    "Anchor",
    "DiffReview",
    "Hunk",
    "Patch",
    "PatchFile",
    "PatchRow",
    "ReviewNote",
    "ReviewNotes",
    "compute_hunk_digest",
    "format_location",
    "format_note",
    "format_review_block",
    "make_hunk_anchor",
    "make_line_anchor",
    "parse_patch",
    "safe_code_span",
    "sanitize_visible",
    "strip_review_literal_lines",
]
