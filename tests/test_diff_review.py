"""Unit tests for the diff review parser, note reconciliation, formatting, and safety."""

from dataclasses import replace

import pytest

from py_agent.interfaces.tui.input.file_index import FilePrompt, attach_paths
from py_agent.interfaces.tui.input.prompt_history import PromptHistory, format_review_addition
from py_agent.interfaces.tui.review import (
    EXCERPT_GUTTER,
    MAX_COMMENT_CHARS,
    MAX_EXCERPT_LINE_CHARS,
    MAX_HUNK_EXCERPT_LINES,
    MAX_NOTE_EXCERPT_CHARS,
    MAX_REVIEW_NOTES,
    REVIEW_HEADER_PREFIX,
    TRUNCATION_SENTINEL,
    ReviewNotes,
    compute_hunk_digest,
    format_location,
    format_note,
    format_review_block,
    make_hunk_anchor,
    make_line_anchor,
    parse_patch,
    safe_code_span,
    sanitize_visible,
    strip_review_literal_lines,
)
from py_agent.interfaces.tui.review.rows import (
    build_note_rows,
    build_patch_rows,
    format_refresh_summary,
)

SAMPLE_PATCH = (
    "diff --git a/src/app.py b/src/app.py\n"
    "index 1111111..2222222 100644\n"
    "--- a/src/app.py\n"
    "+++ b/src/app.py\n"
    "@@ -10,3 +10,4 @@ def run():\n"
    " alpha\n"
    "-old_call()\n"
    "+new_call()\n"
    "+extra_line()\n"
    " omega\n"
)


def test_parse_patch_basic_counts_zero_and_missing() -> None:
    patch_text = (
        "diff --git a/new.py b/new.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+first\n"
        "+second\n"
        "diff --git a/del.py b/del.py\n"
        "deleted file mode 100644\n"
        "--- a/del.py\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-gone\n"
    )
    patch = parse_patch(patch_text, staged=True)
    assert patch.staged is True
    assert not patch.truncated
    assert len(patch.files) == 2

    added_file, deleted_file = patch.files
    assert added_file.old_path is None
    assert added_file.new_path == "new.py"
    assert added_file.display_path == "new.py"
    assert added_file.hunks[0].old_count == 0
    assert added_file.hunks[0].new_count == 2
    assert added_file.hunks[0].complete is True

    assert deleted_file.old_path == "del.py"
    assert deleted_file.new_path is None
    assert deleted_file.display_path == "del.py"
    assert deleted_file.hunks[0].old_count == 1
    assert deleted_file.hunks[0].new_count == 0
    assert deleted_file.hunks[0].rows[0].old_number == 1
    assert deleted_file.hunks[0].rows[0].new_number is None


def test_parse_patch_unusual_paths_and_c_escapes() -> None:
    patch_text = (
        "diff --git a/dir b/file name  b/dir b/file name \n"
        "--- a/dir b/file name \t\n"
        "+++ b/dir b/file name \t2026-01-01\n"
        "@@ -1 +1 @@\n"
        "-before\n"
        "+after\n"
        r'diff --git "a/caf\303\251\t\"q\"\\\z.txt" "b/caf\303\251\t\"q\"\\\z.txt"'
        "\n"
        r'--- "a/caf\303\251\t\"q\"\\\z.txt"'
        "\n"
        r'+++ "b/caf\303\251\t\"q\"\\\z.txt"'
        "\n"
        "@@ -1 +1 @@\n"
        "-x\n"
        "+y\n"
        "diff --git a/a/prefixed.txt b/a/prefixed.txt\n"
        "--- a/a/prefixed.txt\n"
        "+++ b/a/prefixed.txt\n"
        "@@ -1 +1 @@\n"
        "-1\n"
        "+2\n"
        "diff --git no_prefix no_prefix\n"
        "--- plain.txt\n"
        "+++ plain.txt\n"
        "@@ -1 +1 @@\n"
        "-1\n"
        "+2\n"
    )
    patch = parse_patch(patch_text, staged=False)
    assert [f.display_path for f in patch.files] == [
        "dir b/file name ",
        'café\t"q"\\z.txt',
        "a/prefixed.txt",
        "plain.txt",
    ]


def test_parse_patch_header_looking_rows_and_no_newline_marker() -> None:
    patch_text = (
        "--- a/markers.txt\n"
        "+++ b/markers.txt\n"
        "@@ -1,3 +1,3 @@\n"
        "--- not a file header\n"
        "\\ No newline at end of file\n"
        "+++ also not a header\n"
        " keep\n"
        "-tail_old\n"
        "+tail_new\n"
        "\\ No newline at end of file\n"
    )
    patch = parse_patch(patch_text, staged=False)
    assert len(patch.files) == 1
    hunk = patch.files[0].hunks[0]
    assert hunk.complete is True
    assert hunk.rows[0].raw == "--- not a file header"
    assert hunk.rows[0].no_newline is True
    assert hunk.rows[1].raw == "+++ also not a header"
    assert hunk.rows[1].no_newline is False
    assert hunk.rows[4].raw == "+tail_new"
    assert hunk.rows[4].no_newline is True


def test_parse_patch_truncation_modes_and_signed_sentinel_content() -> None:
    empty = parse_patch("", staged=False)
    assert empty.files == ()
    assert not empty.truncated

    before_patch = parse_patch(
        "", staged=True, notice=f"Staged changes\nfoo | 1 +\n{TRUNCATION_SENTINEL}"
    )
    assert before_patch.truncated is True
    assert before_patch.truncated_before_patch is True
    assert before_patch.diagnostics == ("Patch truncated before the first hunk.",)

    literal_sentinel = (
        "diff --git a/doc.txt b/doc.txt\n"
        "--- a/doc.txt\n"
        "+++ b/doc.txt\n"
        "@@ -1,2 +1,2 @@\n"
        f" {TRUNCATION_SENTINEL}\n"
        "-old\n"
        f"+{TRUNCATION_SENTINEL}\n"
    )
    non_trunc = parse_patch(literal_sentinel, staged=False)
    assert non_trunc.truncated is False
    assert non_trunc.files[0].hunks[0].complete is True

    partial = (
        SAMPLE_PATCH
        + "diff --git a/src/two.py b/src/two.py\n"
        + "--- a/src/two.py\n"
        + "+++ b/src/two.py\n"
        + "@@ -1,3 +1,3 @@\n"
        + " line1\n"
        + f"{TRUNCATION_SENTINEL}"
    )
    trunc_patch = parse_patch(partial, staged=False)
    assert trunc_patch.truncated is True
    assert trunc_patch.files[0].complete is True
    assert trunc_patch.files[0].hunks[0].complete is True
    assert trunc_patch.files[1].complete is False
    assert trunc_patch.files[1].hunks[0].complete is False
    assert trunc_patch.files[1].status_note == "truncated hunk"

    header_only_trunc = f"diff --git a/cut.py b/cut.py\n--- a/cut.py\n{TRUNCATION_SENTINEL}"
    cut_patch = parse_patch(header_only_trunc, staged=False)
    assert cut_patch.truncated is True
    assert len(cut_patch.files) == 1
    assert cut_patch.files[0].complete is False
    assert cut_patch.files[0].status_note == "truncated before hunk"


def test_parse_patch_informational_entries_and_early_hunk_stop() -> None:
    patch_text = (
        "diff --cc conflict.py\n"
        "index 111,222..333\n"
        "@@@ -1,1 -1,1 +1,1 @@@\n"
        "++both\n"
        "diff --git a/img.png b/img.png\n"
        "Binary files a/img.png and b/img.png differ\n"
        "diff --git a/raw.bin b/raw.bin\n"
        "GIT binary patch\n"
        "literal 0\n"
        "diff --git a/old.txt b/new.txt\n"
        "similarity index 100%\n"
        "rename from old.txt\n"
        "rename to new.txt\n"
        "diff --git a/script.sh b/script.sh\n"
        "old mode 100644\n"
        "new mode 100755\n"
        "diff --git a/submod b/submod\n"
        "index 1111111..2222222 160000\n"
        "--- a/submod\n"
        "+++ b/submod\n"
        "@@ -1 +1 @@\n"
        "-Subproject commit 1111111\n"
        "+Subproject commit 2222222\n"
        "diff --git a/submod2 b/submod2\n"
        "--- a/submod2\n"
        "+++ b/submod2\n"
        "@@ -1 +1 @@\n"
        "-Subproject commit aaaaaaa\n"
        "+Subproject commit bbbbbbb\n"
        "diff --git a/empty_new.txt b/empty_new.txt\n"
        "new file mode 100644\n"
        "index 0000000..e69de29\n"
        "diff --git a/empty_del.txt b/empty_del.txt\n"
        "deleted file mode 100644\n"
        "index e69de29..0000000\n"
        'diff --git "a/dir b/caf\\303\\251 \\"q\\".bin" "b/dir b/caf\\303\\251 \\"q\\".bin"\n'
        "Binary files differ\n"
        'diff --git a/plain.bin "b/caf\\303\\251.bin"\n'
        "Binary files differ\n"
        'diff --git a/plain2.bin "plain3.bin"\n'
        "Binary files differ\n"
        "diff --git a/old_bin.dat b/new_bin.dat\n"
        "GIT binary patch\n"
        "diff --git a/dir b/space mode.sh b/dir b/space mode.sh\n"
        "old mode 100644\n"
        "new mode 100755\n"
        'diff --git "unclosed\n'
        "diff --git malformed\n"
        "diff --git a/bad.py b/bad.py\n"
        "--- a/bad.py\n"
        "+++ b/bad.py\n"
        "@@ -1,2 +1,2 @@\n"
        " ok\n"
        "unexpected_no_prefix\n"
        "diff --git a/comb2.py b/comb2.py\n"
        "--- a/comb2.py\n"
        "+++ b/comb2.py\n"
        "@@@ -1,1 -1,1 +1,1 @@@\n"
    )
    patch = parse_patch(patch_text, staged=False)
    notes = [(f.display_path, f.status_note, len(f.hunks)) for f in patch.files]
    assert ("conflict.py", "combined diff", 0) in notes
    assert ("img.png", "Binary files a/img.png and b/img.png differ", 0) in notes
    assert ("raw.bin", "binary file", 0) in notes
    assert ("new.txt", "renamed without content changes", 0) in notes
    assert ("script.sh", "mode change", 0) in notes
    assert ("submod", "submodule change", 0) in notes
    assert ("submod2", "submodule change", 0) in notes
    assert ("empty_new.txt", "new file", 0) in notes
    assert ("empty_del.txt", "deleted file", 0) in notes
    assert ('dir b/café "q".bin', "Binary files differ", 0) in notes
    assert ("café.bin", "Binary files differ", 0) in notes
    assert ("plain3.bin", "Binary files differ", 0) in notes
    assert ("new_bin.dat", "binary file", 0) in notes
    assert ("dir b/space mode.sh", "mode change", 0) in notes
    assert ("bad.py", "truncated hunk", 1) in notes
    assert ("comb2.py", "combined diff", 0) in notes
    empty_new = next(f for f in patch.files if f.display_path == "empty_new.txt")
    empty_del = next(f for f in patch.files if f.display_path == "empty_del.txt")
    assert empty_new.old_path is None
    assert empty_new.new_path == "empty_new.txt"
    assert empty_del.old_path == "empty_del.txt"
    assert empty_del.new_path is None


def test_notes_reconciliation_all_statuses_and_ordering() -> None:
    patch1 = parse_patch(SAMPLE_PATCH, staged=False)
    pf = patch1.files[0]
    hunk = pf.hunks[0]
    hunk_anchor = make_hunk_anchor(pf, hunk, 0, staged=False)
    removed_anchor = make_line_anchor(pf, hunk, 0, 1, staged=False)
    added_anchor = make_line_anchor(pf, hunk, 0, 2, staged=False)

    notes = ReviewNotes()
    notes.upsert(added_anchor, "check new_call")
    notes.upsert(removed_anchor, "why remove old_call?")
    notes.upsert(hunk_anchor, "review entire hunk")
    notes.upsert(added_anchor, "updated new_call note")
    assert len(notes) == 3
    saved = notes.get(added_anchor)
    assert saved is not None
    assert saved.text == "updated new_call note"

    ordered = notes.ordered()
    assert [n.original_anchor.side for n in ordered] == ["hunk", "old", "new"]

    moved_patch_text = (
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -25,3 +30,4 @@ def run():\n"
        " alpha\n"
        "-old_call()\n"
        "+new_call()\n"
        "+extra_line()\n"
        " omega\n"
    )
    moved_patch = parse_patch(moved_patch_text, staged=False)
    assert compute_hunk_digest(hunk) == compute_hunk_digest(moved_patch.files[0].hunks[0])
    counts = notes.reconcile(moved_patch)
    assert counts["moved"] == 3
    for note in notes.ordered():
        assert note.status == "moved"
        assert note.current_anchor is not None
        assert note.original_anchor != note.current_anchor

    same_counts = notes.reconcile(patch1)
    assert same_counts["current"] == 3

    clean_counts = notes.reconcile(parse_patch("", staged=False))
    assert clean_counts["stale"] == 3
    assert len(notes) == 3

    trunc_counts = notes.reconcile(
        parse_patch("", staged=False, notice=f"Unstaged\n{TRUNCATION_SENTINEL}")
    )
    assert trunc_counts["unavailable"] == 3
    assert len(notes) == 3

    assert notes.remove(hunk_anchor) is True
    assert notes.remove(hunk_anchor) is False
    assert len(notes) == 2


def test_notes_reconciliation_trivial_duplicate_and_collision_ambiguity() -> None:
    trivial_patch = parse_patch(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -0,0 +1,1 @@\n+}\n",
        staged=False,
    )
    trivial_anchor = make_line_anchor(
        trivial_patch.files[0], trivial_patch.files[0].hunks[0], 0, 0, staged=False
    )
    notes = ReviewNotes()
    notes.upsert(trivial_anchor, "brace note")
    shifted_trivial = parse_patch(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -0,0 +9,1 @@\n+}\n",
        staged=False,
    )
    assert notes.reconcile(shifted_trivial)["ambiguous"] == 1
    assert notes.ordered()[0].current_anchor is None

    dup_patch = parse_patch(
        "diff --git a/a.py b/a.py\n"
        "--- a/a.py\n"
        "+++ b/a.py\n"
        "@@ -0,0 +1,1 @@\n"
        "+same_line()\n"
        "@@ -10,0 +10,1 @@\n"
        "+same_line()\n",
        staged=False,
    )
    one_patch = parse_patch(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -0,0 +1,1 @@\n+same_line()\n",
        staged=False,
    )
    dup_notes = ReviewNotes()
    dup_notes.upsert(
        make_line_anchor(one_patch.files[0], one_patch.files[0].hunks[0], 0, 0, staged=False),
        "unique originally",
    )
    assert dup_notes.reconcile(dup_patch)["ambiguous"] == 1

    # Collision: two distinct notes whose original anchors match the same candidate
    a1 = make_line_anchor(one_patch.files[0], one_patch.files[0].hunks[0], 0, 0, staged=False)
    a2 = replace(a1, new_number=5, hunk_index=1)
    coll_notes = ReviewNotes()
    coll_notes.upsert(a1, "first")
    coll_notes.upsert(a2, "second")
    assert coll_notes.reconcile(one_patch)["ambiguous"] == 2
    assert all(n.current_anchor is None for n in coll_notes.ordered())

    # Incomplete hunk ignored during reconciliation
    incomplete = parse_patch(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@\n+same_line()\n"
        + TRUNCATION_SENTINEL,
        staged=False,
    )
    assert dup_notes.reconcile(incomplete)["unavailable"] == 1


def test_stale_note_does_not_match_in_place_edited_line() -> None:
    before = parse_patch(
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1,1 +1,2 @@\n"
        " keep\n"
        "+foo\n",
        staged=False,
    )
    after = parse_patch(
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1,1 +1,2 @@\n"
        " keep\n"
        "+bar\n",
        staged=False,
    )
    foo_anchor = make_line_anchor(before.files[0], before.files[0].hunks[0], 0, 1, staged=False)
    bar_anchor = make_line_anchor(after.files[0], after.files[0].hunks[0], 0, 1, staged=False)

    notes = ReviewNotes()
    notes.upsert(foo_anchor, "comment on foo")
    counts = notes.reconcile(after)
    assert counts["stale"] == 1
    assert notes.get(bar_anchor) is None
    assert notes.get(foo_anchor) is not None

    patch_rows = build_patch_rows(after, notes)
    bar_row = next(r for r in patch_rows if r.anchor == bar_anchor)
    assert "*" not in bar_row.label.plain

    saved_rows = build_note_rows(notes)
    assert len(saved_rows) == 1
    saved_anchor = saved_rows[0].anchor
    assert saved_anchor == foo_anchor
    updated = notes.upsert(saved_anchor, "revised stale comment")
    assert updated.text == "revised stale comment"
    assert updated.status == "stale"

    notes.upsert(bar_anchor, "comment on bar")
    assert len(notes) == 2
    assert notes.get(bar_anchor) is not None
    assert notes.remove(saved_anchor) is True
    assert len(notes) == 1
    bar_saved = notes.get(bar_anchor)
    assert bar_saved is not None
    assert bar_saved.text == "comment on bar"


def test_notes_max_limit_enforced() -> None:
    lines = "\n".join(f"+line_{i}" for i in range(MAX_REVIEW_NOTES + 1))
    patch = parse_patch(
        f"diff --git a/big.py b/big.py\n--- a/big.py\n+++ b/big.py\n"
        f"@@ -0,0 +1,{MAX_REVIEW_NOTES + 1} @@\n{lines}\n",
        staged=False,
    )
    pf = patch.files[0]
    hunk = pf.hunks[0]
    notes = ReviewNotes()
    for idx in range(MAX_REVIEW_NOTES):
        notes.upsert(make_line_anchor(pf, hunk, 0, idx, staged=False), f"note {idx}")
    with pytest.raises(ValueError, match="limit reached"):
        notes.upsert(make_line_anchor(pf, hunk, 0, MAX_REVIEW_NOTES, staged=False), "overflow")


def test_format_sanitization_code_spans_clipping_and_attachment_safety() -> None:
    dirty = "\x1b[31mred\x1b[0m\t\r\n\x00\x7f\u202ebidi\u2066"
    clean = sanitize_visible(dirty)
    assert "\x1b" not in clean
    assert "\x00" not in clean
    assert "\x7f" not in clean
    assert "\u202e" not in clean
    assert "\u2066" not in clean
    assert "\\x1b[31m" in clean
    assert "\\u202e" in clean

    assert safe_code_span("src/app.py") == "`src/app.py`"
    assert safe_code_span("a`b.py") == "``a`b.py``"
    assert safe_code_span("`lead``tail`") == "``` `lead``tail` ```"

    long_rows = "\n".join(f"+{'x' * (MAX_EXCERPT_LINE_CHARS + 20)}" for _ in range(7))
    big_patch = parse_patch(
        f"diff --git a/dir @trap.txt b/dir @trap.txt\n"
        f"--- a/dir @trap.txt\n"
        f"+++ b/dir @trap.txt\n"
        f"@@ -0,0 +1,7 @@\n{long_rows}\n",
        staged=True,
    )
    pf = big_patch.files[0]
    hunk = pf.hunks[0]
    hunk_anchor = make_hunk_anchor(pf, hunk, 0, staged=True)
    assert len(hunk_anchor.excerpt_lines) == MAX_HUNK_EXCERPT_LINES
    assert hunk_anchor.excerpt_clipped is True

    notes = ReviewNotes()
    note = notes.upsert(hunk_anchor, "see @real.txt\n" + "z" * (MAX_COMMENT_CHARS + 50))
    rendered = format_note(note)
    assert rendered.startswith(f"{REVIEW_HEADER_PREFIX}staged · `dir @trap.txt` · hunk -0,0 +1,7")
    assert f"{EXCERPT_GUTTER} … (clipped)" in rendered
    excerpt_body = "\n".join(
        line[len(EXCERPT_GUTTER) + 1 :]
        for line in rendered.splitlines()
        if line.startswith(EXCERPT_GUTTER) and not line.endswith("(clipped)")
    )
    assert len(excerpt_body) <= MAX_NOTE_EXCERPT_CHARS

    # Verify all status suffixes
    moved_note = replace(
        note,
        status="moved",
        current_anchor=replace(hunk_anchor, old_number=10, new_number=20),
    )
    assert "(moved from hunk -0,0 +1,7 to hunk -10,0 +20,7)" in format_note(moved_note)
    assert "(ambiguous on refresh; original location)" in format_note(
        replace(note, status="ambiguous", current_anchor=None)
    )
    assert "(stale on refresh; original location)" in format_note(
        replace(note, status="stale", current_anchor=None)
    )
    assert "(unavailable (truncated) on refresh; original location)" in format_note(
        replace(note, status="unavailable", current_anchor=None)
    )
    assert format_location(replace(hunk_anchor, side="old", old_number=4)) == "old line 4 (removed)"
    assert format_location(replace(hunk_anchor, side="new", new_number=9)) == "new line 9"

    # Literal attachment safety: @trap.txt in header or excerpt never attaches; @real.txt does
    block = format_review_block(
        [
            replace(
                note,
                original_anchor=replace(
                    hunk_anchor,
                    excerpt_lines=("+ref @trap.txt here",),
                    excerpt_clipped=False,
                ),
                text="inspect @real.txt please",
            )
        ]
    )
    full_typed = f"Draft @draft.txt\n\n{block}"
    stripped = strip_review_literal_lines(full_typed)
    assert "@trap.txt" not in stripped
    assert "@real.txt" in stripped
    assert "@draft.txt" in stripped
    attached = attach_paths(full_typed, full_typed)
    assert isinstance(attached, FilePrompt)
    assert attached.references == ("draft.txt", "real.txt")


def test_prompt_history_and_rows_helpers() -> None:
    history = PromptHistory()
    assert history.browse(-1, "", 0, 1) is None
    history.record("first")
    history.record("first")
    history.record("second\nline2")
    assert history.browse(-1, "draft", 1, 2, at_boundary=True) is None
    assert history.browse(-1, "draft", 0, 1) == ("second\nline2", (0, 6))
    assert history.browse(-1, "second\nline2", 0, 2) == ("first", (0, 5))
    assert history.browse(1, "first", 0, 2, at_boundary=True) is None
    assert history.browse(1, "first", 0, 1) == ("second\nline2", (1, 5))
    assert history.browse(1, "second\nline2", 1, 2) == ("draft", (0, 5))
    assert history.browse(1, "draft", 0, 1) is None
    history.browse(-1, "draft", 0, 1)
    history.reset_browse()
    assert history.browse(1, "draft", 0, 1) is None

    assert format_review_addition("", "Review · x") == "Review · x"
    assert format_review_addition("a\n\n", "Review · x") == "Review · x"
    assert format_review_addition("a\n", "Review · x") == "\nReview · x"
    assert format_review_addition("a", "Review · x") == "\n\nReview · x"

    empty_rows = build_patch_rows(parse_patch("", staged=False), ReviewNotes())
    assert empty_rows[0].kind == "empty"
    empty_notes = build_note_rows(ReviewNotes())
    assert empty_notes[0].kind == "empty"
    assert (
        format_refresh_summary(
            {"current": 1, "moved": 2, "ambiguous": 0, "stale": 1, "unavailable": 0}
        )
        == "Refreshed diff (2 moved, 1 stale)."
    )
    assert (
        format_refresh_summary(
            {"current": 1, "moved": 0, "ambiguous": 0, "stale": 0, "unavailable": 0}
        )
        == "Refreshed diff."
    )
