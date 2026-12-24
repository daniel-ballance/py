"""Tests for workspace file indexing, slash/arg/@file autocomplete, and Composer ergonomics."""

from pathlib import Path

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.widgets import Button

from py_agent.interfaces.tui.input import clipboard as composer_mod
from py_agent.interfaces.tui.input.clipboard import write_system_clipboard
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.input.file_index import extract_at_token, fuzzy_filter_paths
from py_agent.interfaces.tui.input.slash_menu import BUILTIN_SLASH_SPECS, SlashCommandMenu
from py_agent.interfaces.tui.transcript.lifecycle import replace_composer_text
from py_agent.plugins.workspace_files import (
    IGNORED_DIRS,
    complete_path_token,
    expand_at_file_references,
    scan_workspace_files,
)


class _HarnessApp(App[None]):
    """Minimal Textual host capturing Composer custom messages and Ctrl+C delegation."""

    def __init__(self, *, workspace: Path | None = None) -> None:
        super().__init__()
        self._workspace = workspace
        self.slash_menu = SlashCommandMenu()
        self.submitted: list[Composer.Submitted] = []
        self.exit_requested = 0
        self.dequeue_requested = 0
        self.external_editor_requested = 0
        self.copy_last_requested = 0
        self.ctrl_c_calls = 0

    def compose(self) -> ComposeResult:
        yield self.slash_menu
        yield Composer(slash_menu=self.slash_menu, workspace=self._workspace)
        yield Button("Other focus target", id="other-btn")

    def action_ctrl_c(self) -> None:
        self.ctrl_c_calls += 1

    def on_composer_submitted(self, event: Composer.Submitted) -> None:
        self.submitted.append(event)

    def on_composer_exit_requested(self, _event: Composer.ExitRequested) -> None:
        self.exit_requested += 1

    def on_composer_dequeue_requested(self, _event: Composer.DequeueRequested) -> None:
        self.dequeue_requested += 1

    def on_composer_external_editor_requested(
        self, _event: Composer.ExternalEditorRequested
    ) -> None:
        self.external_editor_requested += 1

    def on_composer_copy_last_requested(self, _event: Composer.CopyLastRequested) -> None:
        self.copy_last_requested += 1


def test_scan_workspace_files_prunes_ignored_dirs_and_respects_limit(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "alpha.py").write_text("a = 1", encoding="utf-8")
    (tmp_path / "src" / "pkg" / "beta.py").write_text("b = 2", encoding="utf-8")
    for ignored in (".git", ".venv", "node_modules", "__pycache__", ".py", "dist", "mutants"):
        assert ignored in IGNORED_DIRS
        (tmp_path / ignored).mkdir(parents=True)
        (tmp_path / ignored / "secret.txt").write_text("skip", encoding="utf-8")

    files = scan_workspace_files(tmp_path)
    assert files == ["README.md", "src/pkg/alpha.py", "src/pkg/beta.py"]
    assert scan_workspace_files(tmp_path, limit=2) == ["README.md", "src/pkg/alpha.py"]
    assert scan_workspace_files(tmp_path / "missing") == []


def test_fuzzy_filter_paths_ranks_exact_prefix_basename_substring_subsequence() -> None:
    paths = [
        "docs/guide_file_index.md",
        "src/py_agent/interfaces/tui/input/file_index.py",
        "src/file_index_helper.py",
        "file_index.py",
        "tests/test_f_i_x.py",
    ]
    exact = fuzzy_filter_paths(paths, "file_index.py")
    assert exact[0] == "file_index.py"
    assert exact[1] == "src/py_agent/interfaces/tui/input/file_index.py"

    prefix = fuzzy_filter_paths(paths, "file_index")
    assert prefix[0] == "file_index.py"
    assert prefix[1] == "src/py_agent/interfaces/tui/input/file_index.py"
    assert prefix[2] == "src/file_index_helper.py"

    subseq = fuzzy_filter_paths(paths, "fidx")
    assert "src/py_agent/interfaces/tui/input/file_index.py" in subseq
    assert fuzzy_filter_paths(paths, "", limit=2) == paths[:2]


def test_extract_at_token_boundaries() -> None:
    assert extract_at_token("@src/a.py", 9) == (0, 9, "src/a.py")
    assert extract_at_token("check @foo", 10) == (6, 10, "foo")
    assert extract_at_token("line1\n@bar", 10) == (6, 10, "bar")
    assert extract_at_token("hello @", 7) == (6, 7, "")
    assert extract_at_token("email@example.com", 10) is None
    assert extract_at_token("check @foo ", 11) is None


def test_complete_path_token_files_dirs_and_traversal_rejection(tmp_path: Path) -> None:
    (tmp_path / "src" / "sub").mkdir(parents=True)
    (tmp_path / "src" / "foo_one.py").write_text("1", encoding="utf-8")
    (tmp_path / "src" / "foo_two.py").write_text("2", encoding="utf-8")
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref", encoding="utf-8")

    assert complete_path_token(tmp_path, "sr") == ["src/"]
    assert complete_path_token(tmp_path, "src/foo") == ["src/foo_one.py", "src/foo_two.py"]
    assert complete_path_token(tmp_path, "src/") == ["src/foo_one.py", "src/foo_two.py", "src/sub/"]
    assert complete_path_token(tmp_path, "./READ") == ["./README.md"]
    assert complete_path_token(tmp_path, ".gi") == []
    assert complete_path_token(tmp_path, "../") == []
    assert complete_path_token(tmp_path, "/etc/pass") == []


def test_expand_at_file_references_valid_truncated_and_traversal_blocked(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("SECRET_OUTSIDE", encoding="utf-8")
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    (workspace / "big.txt").write_text("x" * 200, encoding="utf-8")
    (workspace / "binary.bin").write_bytes(b"\x00\x01\xff\xfe")
    escape_link = workspace / "escape.txt"
    escape_link.symlink_to(outside)

    unchanged = "No references or @does/not/exist.py or email@example.com"
    assert expand_at_file_references(unchanged, workspace) == unchanged

    traversal = "Try @../outside.txt and @/etc/passwd and @escape.txt and @binary.bin"
    assert expand_at_file_references(traversal, workspace) == traversal

    expanded = expand_at_file_references(
        "Read @notes.txt and @notes.txt plus @big.txt.",
        workspace,
        max_file_bytes=40,
        max_total_bytes=200,
    )
    assert expanded.count('<referenced_file path="notes.txt">') == 1
    assert '<referenced_file path="notes.txt">\nalpha\nbeta\n</referenced_file>' in expanded
    assert '<referenced_file path="big.txt">' in expanded
    assert "... (truncated)" in expanded
    assert "SECRET_OUTSIDE" not in expanded


def test_slash_menu_builtins_arguments_and_at_mentions() -> None:
    commands = {spec.command for spec in BUILTIN_SLASH_SPECS}
    expected = {
        "/model",
        "/scoped-models",
        "/thinking",
        "/reasoning",
        "/copy",
        "/session",
        "/name",
        "/hotkeys",
        "/export",
    }
    assert expected.issubset(commands)

    menu = SlashCommandMenu()
    menu.set_arg_candidates(
        "/model",
        [("openai:gpt-5", "GPT-5"), ("anthropic:opus", "Claude Opus")],
    )
    menu.set_arg_candidates(
        "/thinking",
        [("off", "Disable thinking"), ("high", "Deep reasoning")],
    )
    menu.set_arg_candidates("/theme", [("tokyo-night", "Tokyo Night"), ("dracula", "Dracula")])
    menu.set_workspace_files(["src/py_agent/interfaces/tui/input/file_index.py", "README.md"])

    assert menu.update_filter("/thi")
    assert menu.selected_spec is not None
    assert menu.selected_spec.command == "/thinking"
    assert menu.apply_selection("/thi") == ("/thinking ", False)

    assert menu.update_filter("/model op")
    assert menu.selected_spec is None
    assert menu.apply_selection("/model op") == ("/model openai:gpt-5", True)

    assert menu.update_filter("/model opus")
    assert menu.apply_selection("/model opus") == ("/model anthropic:opus", True)

    assert menu.update_filter("/theme tok")
    assert menu.apply_selection("/theme tok") == ("/theme tokyo-night", True)

    assert menu.update_filter("/thinking hi")
    assert menu.apply_selection("/thinking hi") == ("/thinking high", True)

    prompt = "Inspect @fidx please"
    assert menu.update_filter(prompt, cursor_offset=13)
    assert menu.apply_selection(prompt, cursor_offset=13) == (
        "Inspect @src/py_agent/interfaces/tui/input/file_index.py  please",
        False,
    )

    assert not menu.update_filter("plain text without triggers")
    assert not menu.is_open


@pytest.mark.tui
async def test_composer_readline_shortcuts_and_undo() -> None:
    app = _HarnessApp()
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.focus()
        composer.insert("alpha beta gamma")
        await pilot.pause()
        assert composer.cursor_location == (0, 16)

        await pilot.press("ctrl+b")
        await pilot.pause()
        assert composer.cursor_location == (0, 15)

        await pilot.press("ctrl+f")
        await pilot.pause()
        assert composer.cursor_location == (0, 16)

        await pilot.press("alt+b")
        await pilot.pause()
        word_left_col = composer.cursor_location[1]
        assert word_left_col < 16

        await pilot.press("alt+left")
        await pilot.pause()
        assert composer.cursor_location[1] < word_left_col

        prev_col = composer.cursor_location[1]
        await pilot.press("alt+f")
        await pilot.pause()
        assert composer.cursor_location[1] > prev_col

        prev_col = composer.cursor_location[1]
        await pilot.press("alt+right")
        await pilot.pause()
        assert composer.cursor_location[1] > prev_col

        composer.move_cursor((0, 0))
        await pilot.press("alt+d")
        await pilot.pause()
        assert not composer.text.startswith("alpha")

        before_undo = composer.text
        await pilot.press("ctrl+underscore")
        await pilot.pause()
        assert composer.text != before_undo


@pytest.mark.tui
async def test_composer_control_signals_ctrl_c_d_x_g_alt_up_and_alt_enter() -> None:
    app = _HarnessApp()
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.focus()

        await pilot.press("ctrl+d")
        await pilot.pause()
        assert app.exit_requested == 1

        composer.insert("abcd")
        composer.move_cursor((0, 1))
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert app.exit_requested == 1
        assert composer.text == "acd"

        await pilot.press("ctrl+x")
        await pilot.pause()
        assert app.copy_last_requested == 1

        composer.select_all()
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.clipboard == "acd"
        assert app.ctrl_c_calls == 0

        composer.move_cursor((0, 3))
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.ctrl_c_calls == 1

        composer.select_all()
        await pilot.press("ctrl+x")
        await pilot.pause()
        assert app.copy_last_requested == 1
        assert composer.text == ""

        await pilot.press("alt+up")
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert app.dequeue_requested == 1
        assert app.external_editor_requested == 1

        composer.insert("normal prompt")
        await pilot.press("enter")
        await pilot.pause()
        composer.insert("queued follow-up")
        await pilot.press("alt+enter")
        await pilot.pause()

        assert [(msg.value, msg.followup) for msg in app.submitted] == [
            ("normal prompt", False),
            ("queued follow-up", True),
        ]


@pytest.mark.tui
async def test_composer_tab_path_completion_focus_guard_and_bash_mode(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "demo_one.py").write_text("1", encoding="utf-8")
    (tmp_path / "src" / "demo_two.py").write_text("2", encoding="utf-8")
    (tmp_path / "README.md").write_text("readme", encoding="utf-8")

    app = _HarnessApp()
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one("#composer", Composer)
        composer.set_workspace(tmp_path)
        composer.focus()

        composer.insert("!git status")
        await pilot.pause()
        assert composer.has_class("bash-mode")
        composer.clear_input()
        await pilot.pause()
        assert not composer.has_class("bash-mode")

        composer.insert("open READ")
        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "open README.md"
        assert app.focused is composer

        composer.clear_input()
        composer.insert("src/de")
        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "src/demo_"
        assert app.focused is composer

        composer.clear_input()
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is composer


@pytest.mark.tui
async def test_composer_menu_completion_and_pasted_history_recall(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "demo_one.py").write_text("1", encoding="utf-8")

    app = _HarnessApp(workspace=tmp_path)
    async with app.run_test(size=(100, 24)) as pilot:
        composer = app.query_one("#composer", Composer)
        menu = app.slash_menu
        menu.set_arg_candidates("/model", [("anthropic:opus", "Opus")])
        menu.set_workspace_files(scan_workspace_files(tmp_path))
        composer.focus()

        composer.insert("/model op")
        await pilot.pause()
        assert menu.is_open
        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "/model anthropic:opus"
        assert not menu.is_open
        assert len(app.submitted) == 0

        composer.clear_input()
        composer.insert("check @demo_o")
        await pilot.pause()
        assert menu.is_open
        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "check @src/demo_one.py "
        assert not menu.is_open

        composer.clear_input()
        big_paste = "\n".join(f"line {idx}" for idx in range(1, 6))
        composer.insert("Review: ")
        composer.post_message(events.Paste(big_paste))
        await pilot.pause()
        assert composer.text == "Review: [paste #1 +5 lines]"
        await pilot.press("enter")
        await pilot.pause()
        assert app.submitted[-1].value == f"Review: {big_paste}"

        await pilot.press("up")
        await pilot.pause()
        assert composer.text == f"Review: {big_paste}"
        assert "[paste #" not in composer.text


async def test_write_system_clipboard_passes_text_plain_mime_to_wl_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, ...]] = []

    class _FakeProc:
        returncode = 0

        async def communicate(self, _payload: bytes | None = None) -> tuple[bytes, bytes]:
            return (b"", b"")

    async def _fake_exec(*args: str, **_kwargs: object) -> _FakeProc:
        captured.append(tuple(args))
        return _FakeProc()

    monkeypatch.setattr(
        composer_mod.shutil,
        "which",
        lambda name: "/usr/bin/wl-copy" if name == "wl-copy" else None,
    )
    monkeypatch.setattr(composer_mod.asyncio, "create_subprocess_exec", _fake_exec)

    assert await write_system_clipboard("copied text")
    assert captured == [("/usr/bin/wl-copy", "--type", "text/plain")]


@pytest.mark.tui
@pytest.mark.parametrize(
    ("prefix", "command"), [("/q", "/quit"), ("/", "/plugins"), ("/", "/session")]
)
async def test_enter_uses_current_command_before_changed_message(prefix, command) -> None:
    """A terminal can deliver Enter before the last TextArea.Changed message is handled."""
    app = _HarnessApp()
    async with app.run_test() as pilot:
        composer = app.query_one(Composer)
        composer.load_text(prefix)
        await pilot.pause()
        selected = app.slash_menu.selected_spec
        assert selected is not None
        assert selected.command != command
        composer.load_text(command)
        await composer._on_key(events.Key("enter", None))
        await pilot.pause()
        assert [message.value for message in app.submitted] == [command]


@pytest.mark.tui
async def test_replace_text_parks_cursor_at_end_so_typing_appends() -> None:
    """Restored queue items and $EDITOR drafts must keep typing at the end, not the start."""
    app = _HarnessApp()
    async with app.run_test() as pilot:
        composer = app.query_one(Composer)
        composer.focus()
        replace_composer_text(composer, "first queued\n\nsecond queued")
        await pilot.pause()
        assert composer.cursor_location == composer.document.end
        await pilot.press("ctrl+u")
        await pilot.press("x")
        await pilot.pause()
        assert composer.text == "first queued\n\nx"
