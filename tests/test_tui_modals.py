"""Headless Textual and unit tests for model/thinking/session modals and export helpers."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from ag_ui.core import (
    AssistantMessage,
    FunctionCall,
    MessagesSnapshotEvent,
    ReasoningMessage,
    TextPart,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from textual.app import App
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static

from py_agent.interfaces.tui.keys.hotkeys import format_hotkeys_reference
from py_agent.interfaces.tui.modals.model_modal import (
    ModelPickerModal,
    ModelSelectionResult,
    ScopedModelsModal,
    ThinkingPickerModal,
    ThinkingSelectionResult,
    cycle_scoped_model,
    fuzzy_match_score,
    resolve_model_query,
)
from py_agent.interfaces.tui.modals.session_modal import (
    SessionPickerModal,
    _format_session_row,
    _matches_session,
)
from py_agent.interfaces.tui.session.export import (
    SessionStatsContext,
    format_session_stats,
    write_session_export,
)
from py_agent.protocol import BackgroundCompactionStats, ModelCatalogEntry, SessionSummary


def _sample_models() -> list[ModelCatalogEntry]:
    return [
        ModelCatalogEntry(
            spec="anthropic:claude-opus-4",
            provider="anthropic",
            model_id="claude-opus-4",
            reasoning_levels=["off", "low", "medium", "high"],
            context_window=200_000,
        ),
        ModelCatalogEntry(
            spec="anthropic:claude-sonnet-4",
            provider="anthropic",
            model_id="claude-sonnet-4",
            reasoning_levels=["off", "low", "high"],
            context_window=200_000,
        ),
        ModelCatalogEntry(
            spec="xai:grok-4",
            provider="xai",
            model_id="grok-4",
            reasoning_levels=["off", "high"],
            context_window=256_000,
        ),
        ModelCatalogEntry(
            spec="google:gemini-2.5-pro",
            provider="google",
            model_id="gemini-2.5-pro",
            reasoning_levels=[],
            context_window=1_000_000,
        ),
        ModelCatalogEntry(
            spec="openrouter:grok-4",
            provider="openrouter",
            model_id="grok-4",
            reasoning_levels=[],
            context_window=128_000,
        ),
    ]


def _sample_sessions() -> list[SessionSummary]:
    return [
        SessionSummary(
            thread_id="t-active",
            run_count=2,
            last_started_at=datetime(2026, 3, 1, 10, 0, tzinfo=UTC),
            label="Alpha Work",
        ),
        SessionSummary(
            thread_id="t-heavy",
            run_count=9,
            last_started_at=datetime(2026, 3, 2, 12, 0, tzinfo=UTC),
            label=None,
            preview="Unexpected timeout",
        ),
        SessionSummary(
            thread_id="t-beta",
            run_count=4,
            last_started_at=datetime(2026, 3, 3, 8, 30, tzinfo=UTC),
            label="Beta Fix",
        ),
    ]


class _ModalHostApp(App[None]):
    """Minimal Textual host app for exercising ModalScreen subclasses."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[object] = []

    def open_modal[T](self, modal: ModalScreen[T]) -> None:
        self.push_screen(modal, callback=self.results.append)


def test_fuzzy_score_and_resolve_model_query() -> None:
    """Verify score ordering and exact/id/fuzzy model query resolution."""
    models = _sample_models()
    exact = fuzzy_match_score("grok-4", "grok-4")
    prefix = fuzzy_match_score("grok", "grok-4")
    substr = fuzzy_match_score("opus", "claude-opus-4")
    subseq = fuzzy_match_score("cop4", "claude-opus-4")
    miss = fuzzy_match_score("zzz", "claude-opus-4")
    assert exact > prefix > substr > subseq > miss == 0
    assert fuzzy_match_score("", "claude") == 1
    assert fuzzy_match_score("claude", "") == 0

    hit, cands = resolve_model_query("ANTHROPIC:CLAUDE-OPUS-4", models)
    assert hit is not None
    assert hit.spec == "anthropic:claude-opus-4"
    assert len(cands) == 1

    unique_id, id_cands = resolve_model_query("claude-sonnet-4", models)
    assert unique_id is not None
    assert unique_id.spec == "anthropic:claude-sonnet-4"
    assert len(id_cands) == 1

    ambig, ambig_cands = resolve_model_query("grok-4", models)
    assert ambig is None
    assert [m.spec for m in ambig_cands] == ["xai:grok-4", "openrouter:grok-4"]

    fuzzy_hit, fuzzy_cands = resolve_model_query("gemini", models)
    assert fuzzy_hit is not None
    assert fuzzy_hit.spec == "google:gemini-2.5-pro"
    assert len(fuzzy_cands) == 1

    empty_hit, empty_cands = resolve_model_query("", models)
    assert empty_hit is None
    assert len(empty_cands) == len(models)


def test_cycle_scoped_model_exact_glob_and_wrap() -> None:
    """Verify exact specs, fnmatchcase globs, wrap-around, and empty fallbacks."""
    models = _sample_models()
    patterns = ["anthropic:*", "google:gemini-2.5-pro"]
    nxt = cycle_scoped_model("anthropic:claude-opus-4", models, patterns, delta=1)
    assert nxt is not None
    assert nxt.spec == "anthropic:claude-sonnet-4"

    wrapped = cycle_scoped_model("google:gemini-2.5-pro", models, patterns, delta=1)
    assert wrapped is not None
    assert wrapped.spec == "anthropic:claude-opus-4"

    prev = cycle_scoped_model("anthropic:claude-opus-4", models, patterns, delta=-1)
    assert prev is not None
    assert prev.spec == "google:gemini-2.5-pro"

    fallback = cycle_scoped_model("openrouter:grok-4", models, (), delta=1)
    assert fallback is not None
    assert fallback.spec == "anthropic:claude-opus-4"

    outside = cycle_scoped_model("xai:grok-4", models, patterns, delta=-1)
    assert outside is not None
    assert outside.spec == "google:gemini-2.5-pro"

    assert cycle_scoped_model("xai:grok-4", models, ["missing:*"]) is None
    assert cycle_scoped_model("xai:grok-4", [], ()) is None


@pytest.mark.tui
async def test_model_picker_search_nav_select_and_save() -> None:
    """Verify ModelPickerModal live filtering, Up/Down nav, Enter, and Ctrl+S."""
    models = _sample_models()
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = ModelPickerModal(
            models,
            "anthropic:claude-opus-4",
            scoped_models=["anthropic:claude-opus-4", "google:gemini-2.5-pro"],
        )
        app.open_modal(modal)
        await pilot.pause()

        search = modal.query_one("#model-search", Input)
        opt_list = modal.query_one("#model-list", OptionList)
        assert app.focused is search
        prompts = [str(opt.prompt) for opt in opt_list.options]
        assert "▸" in prompts[0]
        assert "200k" in prompts[0]
        assert "think" in prompts[0]
        assert "★" in prompts[3]
        assert "1.0M" in prompts[3]

        await pilot.press("down")
        assert app.focused is search
        assert opt_list.highlighted == 1
        await pilot.press("enter")
        await pilot.pause()
        assert app.results[-1] == ModelSelectionResult(
            spec="anthropic:claude-sonnet-4",
            save_default=False,
            reasoning_levels=("off", "low", "high"),
        )

        modal2 = ModelPickerModal(models, "anthropic:claude-opus-4")
        app.open_modal(modal2)
        await pilot.pause()
        for ch in "gemini":
            await pilot.press(ch)
        await pilot.pause()
        assert modal2.query_one("#model-list", OptionList).option_count == 1
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app.results[-1] == ModelSelectionResult(
            spec="google:gemini-2.5-pro",
            save_default=True,
            reasoning_levels=(),
        )


@pytest.mark.tui
async def test_model_picker_tab_scoped_and_escape() -> None:
    """Verify Tab scoped/all toggle and Escape cancellation in ModelPickerModal."""
    models = _sample_models()
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = ModelPickerModal(
            models,
            "anthropic:claude-opus-4",
            scoped_models=["anthropic:claude-opus-4", "xai:grok-4"],
        )
        app.open_modal(modal)
        await pilot.pause()
        opt_list = modal.query_one("#model-list", OptionList)
        assert opt_list.option_count == len(models)

        await pilot.press("tab")
        await pilot.pause()
        assert opt_list.option_count == 2

        await pilot.press("tab")
        await pilot.pause()
        assert opt_list.option_count == len(models)

        await pilot.press("escape")
        await pilot.pause()
        assert app.results[-1] is None


@pytest.mark.tui
async def test_scoped_models_modal_toggle_batches_and_reorder() -> None:
    """Verify ScopedModelsModal toggle, Space, Ctrl+A/X/P, Alt+Up/Down, Ctrl+S."""
    models = _sample_models()
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = ScopedModelsModal(models, ["anthropic:claude-opus-4", "xai:grok-4"])
        app.open_modal(modal)
        await pilot.pause()
        opt_list = modal.query_one("#scoped-list", OptionList)
        assert "[✓] #1" in str(opt_list.get_option_at_index(0).prompt)
        assert "[✓] #2" in str(opt_list.get_option_at_index(1).prompt)

        await pilot.press("down")
        await pilot.press("alt+up")
        await pilot.pause()
        assert opt_list.get_option_at_index(0).id == "xai:grok-4"
        assert opt_list.get_option_at_index(1).id == "anthropic:claude-opus-4"

        await pilot.press("alt+down")
        await pilot.pause()
        assert opt_list.get_option_at_index(0).id == "anthropic:claude-opus-4"

        await pilot.press("space")
        await pilot.pause()
        assert "[ ]" in str(opt_list.get_option_at_index(opt_list.highlighted or 0).prompt)

        await pilot.press("enter")
        await pilot.pause()
        assert "[✓]" in str(opt_list.get_option_at_index(opt_list.highlighted or 0).prompt)

        await pilot.press("up", "ctrl+p")
        await pilot.pause()
        enabled_ids = [
            opt.id for opt in opt_list.options if "[✓]" in str(opt.prompt) and opt.id is not None
        ]
        assert "anthropic:claude-opus-4" in enabled_ids
        assert "anthropic:claude-sonnet-4" in enabled_ids

        await pilot.press("ctrl+p")
        await pilot.pause()
        enabled_after_off = [
            opt.id for opt in opt_list.options if "[✓]" in str(opt.prompt) and opt.id is not None
        ]
        assert "anthropic:claude-opus-4" not in enabled_after_off
        assert "anthropic:claude-sonnet-4" not in enabled_after_off

        await pilot.press("ctrl+x")
        await pilot.pause()
        assert all("[ ]" in str(opt.prompt) for opt in opt_list.options)

        await pilot.press("ctrl+a")
        await pilot.pause()
        assert all("[✓]" in str(opt.prompt) for opt in opt_list.options)

        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app.results[-1] == [m.spec for m in models]


@pytest.mark.tui
async def test_scoped_models_space_types_when_query_non_empty_and_escape() -> None:
    """Verify Space inserts into non-empty search box and Esc cancels ScopedModelsModal."""
    models = _sample_models()
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = ScopedModelsModal(models, [])
        app.open_modal(modal)
        await pilot.pause()
        await pilot.press("a", "space", "b")
        await pilot.pause()
        assert modal.query_one("#scoped-search", Input).value == "a b"
        await pilot.press("escape")
        await pilot.pause()
        assert app.results[-1] is None


@pytest.mark.tui
async def test_thinking_picker_modal_select_save_and_escape() -> None:
    """Verify ThinkingPickerModal selection, Ctrl+S save_default flag, and Escape."""
    levels = ["off", "low", "medium", "high"]
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = ThinkingPickerModal(levels, "low", model="anthropic:claude-opus-4")
        app.open_modal(modal)
        await pilot.pause()
        opt_list = modal.query_one("#thinking-list", OptionList)
        assert opt_list.highlighted == 1

        await pilot.press("down", "enter")
        await pilot.pause()
        assert app.results[-1] == ThinkingSelectionResult(level="medium", save_default=False)

        modal2 = ThinkingPickerModal(levels, "medium", model="anthropic:claude-opus-4")
        app.open_modal(modal2)
        await pilot.pause()
        await pilot.press("down", "ctrl+s")
        await pilot.pause()
        assert app.results[-1] == ThinkingSelectionResult(level="high", save_default=True)

        modal3 = ThinkingPickerModal(levels, "low", model="anthropic:claude-opus-4")
        app.open_modal(modal3)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.results[-1] is None


@pytest.mark.tui
async def test_session_picker_search_sort_named_and_resume() -> None:
    """Verify SessionPickerModal search, Ctrl+S sort cycling, Ctrl+N named-only, and Enter."""
    sessions = _sample_sessions()
    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = SessionPickerModal(sessions, "t-active")
        app.open_modal(modal)
        await pilot.pause()
        opt_list = modal.query_one("#session-list", OptionList)
        assert [opt.id for opt in opt_list.options] == ["t-beta", "t-heavy", "t-active"]

        await pilot.press("ctrl+s")
        await pilot.pause()
        assert [opt.id for opt in opt_list.options] == ["t-heavy", "t-beta", "t-active"]

        await pilot.press("ctrl+s")
        await pilot.pause()
        assert [opt.id for opt in opt_list.options] == ["t-active", "t-beta", "t-heavy"]

        search = modal.query_one(Input)
        search.value = "timeOUT"
        await pilot.pause()
        assert [opt.id for opt in opt_list.options] == ["t-heavy"]
        search.value = "xyz"
        await pilot.pause()
        assert "No matching" in str(modal.query_one("#session-status", Static).render())
        search.value = ""
        await pilot.pause()
        assert "No matching" not in str(modal.query_one("#session-status", Static).render())
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert [opt.id for opt in opt_list.options] == ["t-active", "t-beta"]

        for ch in "beta":
            await pilot.press(ch)
        await pilot.pause()
        assert [opt.id for opt in opt_list.options] == ["t-beta"]

        await pilot.press("enter")
        await pilot.pause()
        assert app.results[-1] == "t-beta"


@pytest.mark.tui
async def test_session_picker_inline_rename_and_delete() -> None:
    """Verify SessionPickerModal Ctrl+R inline rename, Esc cancel, and Ctrl+D delete guard."""
    sessions = _sample_sessions()
    renamed_calls: list[tuple[str, str]] = []
    deleted_calls: list[str] = []

    async def on_rename(thread_id: str, label: str) -> SessionSummary:
        renamed_calls.append((thread_id, label))
        orig = next(s for s in sessions if s.thread_id == thread_id)
        return orig.model_copy(update={"label": label})

    async def on_delete(thread_id: str) -> bool:
        deleted_calls.append(thread_id)
        return True

    app = _ModalHostApp()
    async with app.run_test() as pilot:
        modal = SessionPickerModal(
            sessions,
            "t-active",
            on_rename=on_rename,
            on_delete=on_delete,
        )
        app.open_modal(modal)
        await pilot.pause()
        opt_list = modal.query_one("#session-list", OptionList)
        status = modal.query_one("#session-status", Static)

        await pilot.press("ctrl+d")
        await pilot.pause()
        assert deleted_calls == []
        assert "Cannot delete" in str(status.render())

        await pilot.press("up")
        await pilot.pause()
        assert opt_list.get_option_at_index(opt_list.highlighted or 0).id == "t-heavy"

        await pilot.press("ctrl+r")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.results == []

        await pilot.press("ctrl+r")
        await pilot.pause()
        await pilot.press("enter")
        assert "Enter a name" in str(status.render())
        for ch in "Heavy Run":
            await pilot.press(ch)
        await pilot.press("enter")
        await pilot.pause()
        assert renamed_calls == [("t-heavy", "Heavy Run")]
        assert any("Heavy Run" in str(opt.prompt) for opt in opt_list.options)

        await pilot.press("ctrl+d")
        await pilot.pause()
        assert deleted_calls == ["t-heavy"]
        assert [opt.id for opt in opt_list.options] == ["t-beta", "t-active"]

        await pilot.press("escape")
        await pilot.pause()
        assert app.results[-1] is None


def test_session_stats_and_hotkeys_formatting(tmp_path: Path) -> None:
    """Verify format_session_stats and format_hotkeys_reference output."""
    ctx = SessionStatsContext(
        thread_id="thread-7",
        label="Sprint Polish",
        workspace=str(tmp_path / "demo-ws"),
        db_path=str(tmp_path / "demo-ws" / ".py" / "state.db"),
        model="anthropic:claude-opus-4",
        reasoning="high",
        agent_name="py",
        completed_turns=4,
        input_tokens=12_500,
        output_tokens=3_200,
        cached_tokens=8_000,
        context_used=50_000,
        context_window=200_000,
        tool_names=("run_code", "shell"),
        background_compaction=BackgroundCompactionStats(
            state="ready", applied=1, discarded=2, input_tokens=654, output_tokens=12
        ),
    )
    stats = format_session_stats(ctx)
    assert "thread-7 (Sprint Polish)" in stats
    assert "(anthropic) claude-opus-4" in stats
    assert "thinking: high" in stats
    assert "cached 8.0k" in stats
    assert "25.0%" in stats
    assert "run_code, shell" in stats
    assert "Background compaction: ready · applied 1 · discarded 2 · in 654 · out 12" in stats

    hotkeys = format_hotkeys_reference()
    for section in (
        "App",
        "Editor",
        "Model & Thinking Modals",
        "Scoped Models Modal",
        "Session Picker",
    ):
        assert section in hotkeys
    assert "Ctrl+P / Alt+P" in hotkeys
    assert "Shift+Ctrl+P" not in hotkeys


def test_write_session_export_html_and_markdown(tmp_path: Path) -> None:
    """Verify default HTML export escaping and `.md` Markdown transcript export."""
    snapshot = MessagesSnapshotEvent(
        messages=[
            UserMessage(id="u1", content=[TextPart(text="Check <script>alert(1)</script>")]),
            ReasoningMessage(id="r1", content="Inspecting <b>plan</b>"),
            AssistantMessage(
                id="a1",
                content="Done & verified <tag>.",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        function=FunctionCall(name="shell", arguments='{"command": "echo <img>"}'),
                    ),
                ],
            ),
            ToolMessage(id="t1", tool_call_id="c1", content="<img> output"),
        ],
    )
    html_path = write_session_export(
        tmp_path,
        snapshot,
        thread_id="sess-1",
        model="anthropic:claude-opus-4",
        label="Audit <XSS>",
    )
    assert html_path == tmp_path / ".py" / "exports" / "sess-1.html"
    html_text = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "<script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "&lt;XSS&gt;" in html_text
    assert "&lt;b&gt;plan&lt;/b&gt;" in html_text
    assert "&lt;img&gt;" in html_text

    md_path = write_session_export(
        tmp_path,
        snapshot,
        thread_id="sess-1",
        model="anthropic:claude-opus-4",
        label="Audit",
        destination="exports/transcript.md",
    )
    assert md_path == tmp_path / "exports" / "transcript.md"
    md_text = md_path.read_text(encoding="utf-8")
    assert "# Py Session: Audit (sess-1)" in md_text
    assert "## User" in md_text
    assert "### Thinking" in md_text
    assert "### Tool Call: `shell`" in md_text
    assert "### Tool Result (`c1`)" in md_text
    assert "## Assistant" in md_text


def test_repeated_sessions_keep_a_distinct_key_in_compact_rows() -> None:
    session = SessionSummary(
        thread_id="py-abcde",
        run_count=5,
        preview="Check the login screen",
        latest_prompt="Fix the alignment",
        last_started_at=datetime.now(UTC),
        parent_thread_id="root",
    )
    assert _matches_session(session, "alignment", named_only=False)
    for width in (42, 90):
        row = _format_session_row(session, "", width, repeated=True)
        assert "abcde" in row.plain
        assert "fork" in row.plain
        assert row.cell_length == width
        assert ("alignment" in row.plain) == (width == 90)
