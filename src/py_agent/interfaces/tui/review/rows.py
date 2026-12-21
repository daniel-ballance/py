"""Pure OptionList row builders for Py's interactive diff review modal."""

from dataclasses import dataclass
from typing import Literal

from textual.content import Content

from py_agent.interfaces.tui.chrome.indicators import styled
from py_agent.interfaces.tui.review.format import format_location, sanitize_visible
from py_agent.interfaces.tui.review.notes import (
    Anchor,
    ReviewNotes,
    make_hunk_anchor,
    make_line_anchor,
)
from py_agent.interfaces.tui.review.patch import Hunk, Patch, PatchFile, PatchRow

_ROW_STYLES = {
    "added": "#9ece6a",
    "removed": "#f7768e",
    "context": "",
    "file": "bold #7aa2f7",
    "hunk": "bold #7dcfff",
    "muted": "#787c99",
    "badge": "bold #e0af68",
    "note": "#e0af68",
}


@dataclass(frozen=True, slots=True)
class RowEntry:
    """One rendered row in the diff review OptionList."""

    kind: Literal["file", "hunk", "line", "note", "empty"]
    label: Content
    preview: str
    anchor: Anchor | None = None
    annotatable: bool = False
    message: str = ""


def _line_label(row: PatchRow, *, noted: bool) -> Content:
    old_col = f"{row.old_number:>4}" if row.old_number is not None else "    "
    new_col = f"{row.new_number:>4}" if row.new_number is not None else "    "
    mark = styled("*", _ROW_STYLES["badge"]) if noted else Content(" ")
    text = sanitize_visible(row.raw)
    style = _ROW_STYLES[row.kind]
    body = styled(text, style) if style else Content(text)
    return Content.assemble(
        styled(f"{old_col} {new_col} ", _ROW_STYLES["muted"]), mark, Content(" "), body
    )


def _hunk_label(hunk: Hunk, *, noted: bool) -> Content:
    suffix = f" {sanitize_visible(hunk.heading)}" if hunk.heading else ""
    tail = "" if hunk.complete else " [incomplete]"
    mark = styled("* ", _ROW_STYLES["badge"]) if noted else Content("  ")
    header = (
        f"@@ -{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count} @@{suffix}{tail}"
    )
    return Content.assemble(mark, styled(header, _ROW_STYLES["hunk"]))


def _file_entry(patch_file: PatchFile) -> RowEntry:
    name = sanitize_visible(patch_file.display_path)
    note = sanitize_visible(patch_file.status_note)
    heading = f"{name} ({note})" if name and note else (name or note or "unnamed file")
    msg = (
        f"Non-annotatable: {note}."
        if note and not patch_file.hunks
        else "Select a hunk or line to add a note."
    )
    return RowEntry(
        kind="file",
        label=styled(f"File: {heading}", _ROW_STYLES["file"]),
        preview=f"File: {heading}",
        message=msg,
    )


def _hunk_entries(
    patch: Patch, patch_file: PatchFile, hunk: Hunk, hunk_index: int, notes: ReviewNotes
) -> list[RowEntry]:
    entries: list[RowEntry] = []
    hunk_anchor = (
        make_hunk_anchor(patch_file, hunk, hunk_index, staged=patch.staged)
        if hunk.complete
        else None
    )
    noted_hunk = hunk_anchor is not None and notes.get(hunk_anchor) is not None
    path = sanitize_visible(patch_file.display_path)
    hunk_range = f"-{hunk.old_start},{hunk.old_count} +{hunk.new_start},{hunk.new_count}"
    entries.append(
        RowEntry(
            kind="hunk",
            label=_hunk_label(hunk, noted=noted_hunk),
            preview=f"{path} · hunk {hunk_range}",
            anchor=hunk_anchor,
            annotatable=hunk.complete,
            message="" if hunk.complete else "Incomplete truncated hunk cannot be annotated.",
        )
    )
    for row_index, row in enumerate(hunk.rows):
        anchor = (
            make_line_anchor(patch_file, hunk, hunk_index, row_index, staged=patch.staged)
            if hunk.complete
            else None
        )
        noted = anchor is not None and notes.get(anchor) is not None
        entries.append(
            RowEntry(
                kind="line",
                label=_line_label(row, noted=noted),
                preview=f"{path} · {sanitize_visible(row.raw)}",
                anchor=anchor,
                annotatable=hunk.complete,
                message="" if hunk.complete else "Incomplete truncated hunk cannot be annotated.",
            )
        )
    return entries


def build_patch_rows(patch: Patch, notes: ReviewNotes) -> list[RowEntry]:
    """Build OptionList rows for the unified patch browsing view."""
    if not patch.files:
        msg = patch.diagnostics[0] if patch.diagnostics else "No diff hunks to review."
        return [RowEntry("empty", styled(msg, _ROW_STYLES["muted"]), msg, message=msg)]
    entries: list[RowEntry] = []
    for patch_file in patch.files:
        entries.append(_file_entry(patch_file))
        for hunk_index, hunk in enumerate(patch_file.hunks):
            entries.extend(_hunk_entries(patch, patch_file, hunk, hunk_index, notes))
    return entries


def build_note_rows(notes: ReviewNotes) -> list[RowEntry]:
    """Build OptionList rows for the saved review notes view."""
    ordered = notes.ordered()
    if not ordered:
        msg = "No saved review notes yet. Press Tab for patch view."
        return [RowEntry("empty", styled(msg, _ROW_STYLES["muted"]), msg, message=msg)]
    entries: list[RowEntry] = []
    for note in ordered:
        shown = note.current_anchor or note.original_anchor
        loc = format_location(shown)
        path = sanitize_visible(shown.display_path)
        text = sanitize_visible(note.text)
        label = Content.assemble(
            styled(f"[{note.status}] ", _ROW_STYLES["note"]),
            Content(f"{path} · {loc} — {text}"),
        )
        entries.append(
            RowEntry(
                kind="note",
                label=label,
                preview=f"{path} · {loc} ({note.status}): {text}",
                anchor=shown,
                annotatable=True,
            )
        )
    return entries


def format_refresh_summary(counts: dict[str, int]) -> str:
    """Summarize non-current note reconciliation counts after a refresh."""
    parts = [
        f"{counts[key]} {key}"
        for key in ("moved", "ambiguous", "stale", "unavailable")
        if counts[key]
    ]
    return f"Refreshed diff ({', '.join(parts)})." if parts else "Refreshed diff."
