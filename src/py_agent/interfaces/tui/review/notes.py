"""Review note anchors, refresh reconciliation, and deterministic ordering."""

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Literal

from py_agent.interfaces.tui.review.patch import Hunk, Patch, PatchFile

MAX_REVIEW_NOTES = 32
MAX_HUNK_EXCERPT_LINES = 5
NoteStatus = Literal["current", "moved", "ambiguous", "stale", "unavailable"]
_TRIVIAL_TOKENS = frozenset(
    {"}", ")", "]", "{", "(", "[", "pass", "return", "else:", "break", "continue"}
)
_SIDE_RANK = {"hunk": 0, "old": 1, "new": 2}
_STATUS_RANK = {"current": 0, "moved": 1, "ambiguous": 2, "stale": 3, "unavailable": 4}


@dataclass(frozen=True, slots=True)
class Anchor:
    """Immutable diff location and surrounding context for a review note."""

    staged: bool
    old_path: str | None
    new_path: str | None
    side: Literal["old", "new", "hunk"]
    old_number: int | None
    new_number: int | None
    row_kind: Literal["added", "removed", "context", "hunk"]
    target_raw: str
    before_context: tuple[str, ...]
    after_context: tuple[str, ...]
    no_newline: bool
    hunk_digest: str
    hunk_index: int
    row_index: int
    excerpt_lines: tuple[str, ...]
    old_count: int = 0
    new_count: int = 0
    excerpt_clipped: bool = False

    @property
    def display_path(self) -> str:
        """Return the canonical path for display and deterministic sorting."""
        return self.new_path or self.old_path or ""


@dataclass(frozen=True, slots=True)
class ReviewNote:
    """User-authored review note bound to an immutable original anchor."""

    original_anchor: Anchor
    current_anchor: Anchor | None
    text: str
    status: NoteStatus
    creation_sequence: int


def compute_hunk_digest(hunk: Hunk) -> str:
    """Compute a SHA-256 digest of hunk counts, heading, and signed rows."""
    payload = json.dumps(
        [
            hunk.old_count,
            hunk.new_count,
            hunk.heading,
            [[row.raw, row.no_newline] for row in hunk.rows],
        ],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_line_anchor(
    patch_file: PatchFile, hunk: Hunk, hunk_index: int, row_index: int, *, staged: bool
) -> Anchor:
    """Build a line anchor with up to two signed context rows before and after."""
    row = hunk.rows[row_index]
    side: Literal["old", "new"] = "old" if row.kind == "removed" else "new"
    before = tuple(item.raw for item in hunk.rows[max(0, row_index - 2) : row_index])
    after = tuple(item.raw for item in hunk.rows[row_index + 1 : row_index + 3])
    return Anchor(
        staged=staged,
        old_path=patch_file.old_path,
        new_path=patch_file.new_path,
        side=side,
        old_number=row.old_number,
        new_number=row.new_number,
        row_kind=row.kind,
        target_raw=row.raw,
        before_context=before,
        after_context=after,
        no_newline=row.no_newline,
        hunk_digest=compute_hunk_digest(hunk),
        hunk_index=hunk_index,
        row_index=row_index,
        excerpt_lines=(row.raw,),
    )


def make_hunk_anchor(patch_file: PatchFile, hunk: Hunk, hunk_index: int, *, staged: bool) -> Anchor:
    """Build a hunk-level anchor with bounded excerpt records."""
    suffix = f" {hunk.heading}" if hunk.heading else ""
    header = f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@{suffix}"
    return Anchor(
        staged=staged,
        old_path=patch_file.old_path,
        new_path=patch_file.new_path,
        side="hunk",
        old_number=hunk.old_start,
        new_number=hunk.new_start,
        old_count=hunk.old_count,
        new_count=hunk.new_count,
        row_kind="hunk",
        target_raw=header,
        before_context=(),
        after_context=(),
        no_newline=False,
        hunk_digest=compute_hunk_digest(hunk),
        hunk_index=hunk_index,
        row_index=-1,
        excerpt_lines=tuple(row.raw for row in hunk.rows[:MAX_HUNK_EXCERPT_LINES]),
        excerpt_clipped=len(hunk.rows) > MAX_HUNK_EXCERPT_LINES,
    )


def _coord_key(anchor: Anchor) -> tuple[object, ...]:
    return (
        anchor.staged,
        anchor.old_path,
        anchor.new_path,
        anchor.side,
        anchor.old_number,
        anchor.new_number,
        anchor.hunk_index,
        anchor.row_index,
    )


def _match_key(anchor: Anchor) -> tuple[object, ...]:
    if anchor.side == "hunk":
        return (
            anchor.staged,
            anchor.old_path,
            anchor.new_path,
            "hunk",
            "hunk",
            anchor.hunk_digest,
        )
    return (
        anchor.staged,
        anchor.old_path,
        anchor.new_path,
        anchor.side,
        anchor.row_kind,
        anchor.target_raw,
        anchor.before_context,
        anchor.after_context,
        anchor.no_newline,
    )


def _same_coords(left: Anchor, right: Anchor) -> bool:
    if left.side == "hunk":
        return (
            left.old_number == right.old_number
            and left.new_number == right.new_number
            and left.old_count == right.old_count
            and left.new_count == right.new_count
        )
    return left.old_number == right.old_number and left.new_number == right.new_number


def _is_trivial_line(target_raw: str) -> bool:
    content = target_raw[1:].strip() if target_raw else ""
    return not content or content in _TRIVIAL_TOKENS


def _build_candidates(patch: Patch) -> dict[tuple[object, ...], list[Anchor]]:
    index: dict[tuple[object, ...], list[Anchor]] = {}
    for patch_file in patch.files:
        for hunk_index, hunk in enumerate(patch_file.hunks):
            if not hunk.complete:
                continue
            hunk_anchor = make_hunk_anchor(patch_file, hunk, hunk_index, staged=patch.staged)
            index.setdefault(_match_key(hunk_anchor), []).append(hunk_anchor)
            for row_index in range(len(hunk.rows)):
                line_anchor = make_line_anchor(
                    patch_file, hunk, hunk_index, row_index, staged=patch.staged
                )
                index.setdefault(_match_key(line_anchor), []).append(line_anchor)
    return index


def _resolve_single(
    orig: Anchor, matches: list[Anchor], *, truncated: bool
) -> tuple[NoteStatus, Anchor | None]:
    if not matches:
        return ("unavailable" if truncated else "stale"), None
    if len(matches) > 1:
        return "ambiguous", None
    candidate = matches[0]
    if _same_coords(orig, candidate):
        return "current", candidate
    if (
        orig.side != "hunk"
        and _is_trivial_line(orig.target_raw)
        and not orig.before_context
        and not orig.after_context
    ):
        return "ambiguous", None
    return "moved", candidate


def _sort_key(note: ReviewNote) -> tuple[object, ...]:
    anchor = note.current_anchor or note.original_anchor
    line_num = (anchor.old_number or 0) if anchor.side != "new" else (anchor.new_number or 0)
    return (
        anchor.display_path,
        anchor.hunk_index,
        anchor.row_index,
        _SIDE_RANK[anchor.side],
        line_num,
        _STATUS_RANK[note.status],
        note.creation_sequence,
    )


class ReviewNotes:
    """In-memory collection of diff review notes with refresh reconciliation."""

    def __init__(self) -> None:
        self._notes: list[ReviewNote] = []
        self._next_sequence = 1

    def __len__(self) -> int:
        return len(self._notes)

    def _find_index(self, anchor: Anchor) -> int | None:
        key = _coord_key(anchor)
        for idx, note in enumerate(self._notes):
            matched = (
                _coord_key(note.current_anchor) == key
                if note.current_anchor is not None
                else anchor == note.original_anchor
            )
            if matched:
                return idx
        return None

    def get(self, anchor: Anchor) -> ReviewNote | None:
        """Return the saved note attached to anchor, if any."""
        idx = self._find_index(anchor)
        return None if idx is None else self._notes[idx]

    def upsert(self, anchor: Anchor, text: str) -> ReviewNote:
        """Create or update a review note on anchor, enforcing MAX_REVIEW_NOTES."""
        idx = self._find_index(anchor)
        if idx is not None:
            updated = replace(self._notes[idx], text=text)
            self._notes[idx] = updated
            return updated
        if len(self._notes) >= MAX_REVIEW_NOTES:
            msg = f"Review note limit reached ({MAX_REVIEW_NOTES} notes)."
            raise ValueError(msg)
        note = ReviewNote(
            original_anchor=anchor,
            current_anchor=anchor,
            text=text,
            status="current",
            creation_sequence=self._next_sequence,
        )
        self._next_sequence += 1
        self._notes.append(note)
        return note

    def remove(self, anchor: Anchor) -> bool:
        """Remove the note attached to anchor and return whether one was removed."""
        idx = self._find_index(anchor)
        if idx is None:
            return False
        self._notes.pop(idx)
        return True

    def reconcile(self, patch: Patch) -> dict[str, int]:
        """Reconcile all saved notes against a refreshed patch without deleting any."""
        candidates = _build_candidates(patch)
        truncated = patch.truncated or patch.truncated_before_patch
        resolved: list[tuple[NoteStatus, Anchor | None]] = [
            _resolve_single(
                note.original_anchor,
                candidates.get(_match_key(note.original_anchor), []),
                truncated=truncated,
            )
            for note in self._notes
        ]
        claims: dict[tuple[object, ...], list[int]] = {}
        for idx, (_, current) in enumerate(resolved):
            if current is not None:
                claims.setdefault(_coord_key(current), []).append(idx)
        for indices in claims.values():
            if len(indices) > 1:
                for idx in indices:
                    resolved[idx] = ("ambiguous", None)
        counts: dict[str, int] = {
            "current": 0,
            "moved": 0,
            "ambiguous": 0,
            "stale": 0,
            "unavailable": 0,
        }
        for idx, (status, current) in enumerate(resolved):
            self._notes[idx] = replace(self._notes[idx], current_anchor=current, status=status)
            counts[status] += 1
        return counts

    def ordered(self) -> tuple[ReviewNote, ...]:
        """Return all notes in deterministic patch traversal order."""
        return tuple(sorted(self._notes, key=_sort_key))
