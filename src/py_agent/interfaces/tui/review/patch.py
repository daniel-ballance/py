"""Pure unified diff parser for Py's interactive TUI diff review modal."""

import re
from dataclasses import dataclass, field, replace
from typing import Literal

TRUNCATION_SENTINEL = "… Git output truncated."
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_C_ESCAPES: dict[str, bytes] = {
    '"': b'"',
    "\\": b"\\",
    "a": b"\a",
    "b": b"\b",
    "f": b"\f",
    "n": b"\n",
    "r": b"\r",
    "t": b"\t",
    "v": b"\v",
}
_OCTAL_DIGITS = frozenset("01234567")
_MODE_PREFIXES = ("old mode ", "new mode ", "new file mode ", "deleted file mode ")
_MIN_QUOTED_LEN = 2
_COMBINED_HEADER_PARTS = 3


@dataclass(frozen=True, slots=True)
class PatchRow:
    """One signed line inside a unified diff hunk."""

    kind: Literal["added", "removed", "context"]
    old_number: int | None
    new_number: int | None
    raw: str
    no_newline: bool = False


@dataclass(frozen=True, slots=True)
class Hunk:
    """One unified diff hunk with line coordinates and completeness state."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    heading: str
    rows: tuple[PatchRow, ...]
    complete: bool


@dataclass(frozen=True, slots=True)
class PatchFile:
    """One file entry in a parsed unified diff."""

    old_path: str | None
    new_path: str | None
    hunks: tuple[Hunk, ...]
    complete: bool
    status_note: str = ""

    @property
    def display_path(self) -> str:
        """Return the canonical path for display and deterministic sorting."""
        return self.new_path or self.old_path or ""


@dataclass(frozen=True, slots=True)
class Patch:
    """Parsed diff snapshot for either staged or unstaged changes."""

    staged: bool
    files: tuple[PatchFile, ...]
    truncated: bool = False
    truncated_before_patch: bool = False
    diagnostics: tuple[str, ...] = ()


@dataclass(slots=True)
class _FileBuilder:
    old_path: str | None = None
    new_path: str | None = None
    hunks: list[Hunk] = field(default_factory=list)
    combined: bool = False
    binary: bool = False
    submodule: bool = False
    status_note: str = ""
    saw_header: bool = False

    def build(self, *, trailing_truncated: bool = False) -> PatchFile | None:
        if self.combined or self.binary or self.submodule:
            note = self.status_note or "combined diff"
            return PatchFile(self.old_path, self.new_path, (), complete=True, status_note=note)
        if self.hunks:
            all_complete = all(hunk.complete for hunk in self.hunks)
            note = "" if all_complete else "truncated hunk"
            return PatchFile(
                self.old_path,
                self.new_path,
                tuple(self.hunks),
                complete=all_complete,
                status_note=note,
            )
        if trailing_truncated and self.saw_header:
            return PatchFile(
                self.old_path,
                self.new_path,
                (),
                complete=False,
                status_note=self.status_note or "truncated before hunk",
            )
        if self.old_path is not None or self.new_path is not None or self.status_note:
            return PatchFile(
                self.old_path,
                self.new_path,
                (),
                complete=True,
                status_note=self.status_note or "metadata change",
            )
        return None


def _decode_c_quoted(body: str) -> str:
    buf = bytearray()
    idx = 0
    length = len(body)
    while idx < length:
        ch = body[idx]
        if ch != "\\" or idx + 1 >= length:
            buf.extend(ch.encode("utf-8"))
            idx += 1
            continue
        nxt = body[idx + 1]
        if nxt in _C_ESCAPES:
            buf.extend(_C_ESCAPES[nxt])
            idx += 2
        elif idx + 3 < length and all(c in _OCTAL_DIGITS for c in body[idx + 1 : idx + 4]):
            buf.append(int(body[idx + 1 : idx + 4], 8) & 0xFF)
            idx += 4
        else:
            buf.extend(nxt.encode("utf-8"))
            idx += 2
    return buf.decode("utf-8", errors="replace")


def _unquote_path(raw: str) -> str:
    if len(raw) >= _MIN_QUOTED_LEN and raw[0] == '"' and raw[-1] == '"':
        return _decode_c_quoted(raw[1:-1])
    return raw


def _parse_header_path(line: str, prefix: str, strip_prefix: str) -> str | None:
    raw_path = line[len(prefix) :].split("\t", 1)[0]
    if raw_path == "/dev/null":
        return None
    path = _unquote_path(raw_path)
    if strip_prefix and path.startswith(strip_prefix):
        return path[len(strip_prefix) :]
    return path


def _is_submodule_hunk(rows: list[PatchRow]) -> bool:
    return bool(rows) and all(
        row.raw.startswith(("-Subproject commit ", "+Subproject commit ")) for row in rows
    )


def _consume_hunk_row(
    line: str, old_line: int, new_line: int, old_rem: int, new_rem: int
) -> tuple[PatchRow, int, int, int, int] | None:
    if line.startswith("-") and old_rem > 0:
        return PatchRow("removed", old_line, None, line), old_line + 1, new_line, 1, 0
    if line.startswith("+") and new_rem > 0:
        return PatchRow("added", None, new_line, line), old_line, new_line + 1, 0, 1
    if line.startswith(" ") and old_rem > 0 and new_rem > 0:
        return PatchRow("context", old_line, new_line, line), old_line + 1, new_line + 1, 1, 1
    return None


def _parse_hunk(lines: list[str], start_idx: int, match: re.Match[str]) -> tuple[Hunk, int]:
    old_start = int(match.group(1))
    old_count = 1 if match.group(2) is None else int(match.group(2))
    new_start = int(match.group(3))
    new_count = 1 if match.group(4) is None else int(match.group(4))
    heading = match.group(5).strip()
    old_line, new_line = old_start, new_start
    old_seen, new_seen = 0, 0
    rows: list[PatchRow] = []
    idx = start_idx + 1
    while idx < len(lines) and (old_seen < old_count or new_seen < new_count):
        line = lines[idx]
        if line == "\\ No newline at end of file":
            if rows:
                rows[-1] = replace(rows[-1], no_newline=True)
            idx += 1
            continue
        step = _consume_hunk_row(
            line, old_line, new_line, old_count - old_seen, new_count - new_seen
        )
        if step is None:
            break
        row, old_line, new_line, d_old, d_new = step
        rows.append(row)
        old_seen += d_old
        new_seen += d_new
        idx += 1
    if idx < len(lines) and lines[idx] == "\\ No newline at end of file" and rows:
        rows[-1] = replace(rows[-1], no_newline=True)
        idx += 1
    complete = old_seen == old_count and new_seen == new_count
    hunk = Hunk(old_start, old_count, new_start, new_count, heading, tuple(rows), complete)
    return hunk, idx


def _handle_mode_or_binary(builder: _FileBuilder, line: str) -> None:
    if line.startswith("Binary files ") or line == "GIT binary patch":
        builder.binary = True
        builder.status_note = line if line.startswith("Binary files ") else "binary file"
    elif line.startswith("@@@"):
        builder.combined = True
        builder.status_note = "combined diff"
    elif line.endswith(" 160000") and line.startswith((*_MODE_PREFIXES, "index ")):
        builder.submodule = True
        builder.status_note = "submodule change"
    elif line.startswith(_MODE_PREFIXES) and not builder.status_note:
        builder.status_note = "mode change"


def _handle_meta_line(builder: _FileBuilder, line: str) -> None:
    if line.startswith("--- "):
        builder.old_path = _parse_header_path(line, "--- ", "a/")
    elif line.startswith("+++ "):
        builder.new_path = _parse_header_path(line, "+++ ", "b/")
    elif line.startswith("rename from "):
        builder.old_path = _unquote_path(line[12:])
        builder.status_note = "renamed without content changes"
    elif line.startswith("rename to "):
        builder.new_path = _unquote_path(line[10:])
        builder.status_note = "renamed without content changes"
    else:
        _handle_mode_or_binary(builder, line)


def _start_file(line: str) -> _FileBuilder:
    builder = _FileBuilder(saw_header=True)
    if line.startswith(("diff --cc ", "diff --combined ")):
        builder.combined = True
        builder.status_note = "combined diff"
        parts = line.split(" ", 2)
        if len(parts) == _COMBINED_HEADER_PARTS:
            builder.new_path = _unquote_path(parts[2])
    return builder


def _flush_builder(
    files: list[PatchFile], builder: _FileBuilder | None, *, trailing_truncated: bool = False
) -> None:
    if builder is None:
        return
    built = builder.build(trailing_truncated=trailing_truncated)
    if built is not None:
        files.append(built)


def parse_patch(patch_text: str, *, staged: bool, notice: str = "") -> Patch:
    """Parse unified Git diff text into files, hunks, and rows without I/O."""
    if not patch_text:
        if notice.endswith(TRUNCATION_SENTINEL):
            return Patch(
                staged=staged,
                files=(),
                truncated=True,
                truncated_before_patch=True,
                diagnostics=("Patch truncated before the first hunk.",),
            )
        return Patch(staged=staged, files=())
    lines = patch_text.split("\n")
    if patch_text.endswith("\n"):
        lines.pop()
    truncated = bool(lines and lines[-1] == TRUNCATION_SENTINEL)
    if truncated:
        lines.pop()
    files: list[PatchFile] = []
    builder: _FileBuilder | None = None
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith(("diff --git ", "diff --cc ", "diff --combined ")):
            _flush_builder(files, builder)
            builder = _start_file(line)
            idx += 1
            continue
        if builder is None:
            builder = _FileBuilder()
        if not builder.combined and not builder.binary and (match := _HUNK_RE.match(line)):
            hunk, idx = _parse_hunk(lines, idx, match)
            if _is_submodule_hunk(list(hunk.rows)):
                builder.submodule = True
                builder.status_note = "submodule change"
            else:
                builder.hunks.append(hunk)
            continue
        _handle_meta_line(builder, line)
        idx += 1
    _flush_builder(files, builder, trailing_truncated=truncated)
    diagnostics = ("Patch output was truncated.",) if truncated else ()
    return Patch(staged=staged, files=tuple(files), truncated=truncated, diagnostics=diagnostics)
