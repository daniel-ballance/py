"""Validate the terminal's single-cell icons and the session label column."""

from pathlib import Path
from unicodedata import east_asian_width

import pytest
from textual.app import App
from textual.content import Content
from textual.widgets import Static

from py_agent.interfaces.tui.chrome.chrome import _truncate_content
from py_agent.interfaces.tui.chrome.indicators import render_unified_diff
from py_agent.interfaces.tui.chrome.panels import PanelDetail
from py_agent.interfaces.tui.chrome.plugin_view import reload_notice
from py_agent.interfaces.tui.prompts.approvals import ApprovalDialog
from py_agent.interfaces.tui.transcript.widgets import ReasoningCard, SessionStatsCard
from py_agent.plugins.builtin.plan_view import _MARKS
from py_agent.protocol import ApprovalRequest, PluginInfo, ReloadSummary

_PRIMARY_FONT_TYPOGRAPHY = frozenset("·…•—↑↓←→★─━└")


def test_terminal_markers_are_single_cell() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "py_agent"
    views = [*(root / "interfaces/tui").glob("*.py"), *(root / "plugins/builtin").glob("*view.py")]
    for view in views:
        source = view.read_text()
        if view.name == "banner.py":
            source = source.translate(str.maketrans("", "", "▀▄█"))
        if view.name == "export.py":
            source = source.partition("def _html_card(")[0]
        risky = {
            char
            for char in source
            if east_asian_width(char) in {"A", "W", "F"} and char not in _PRIMARY_FONT_TYPOGRAPHY
        }
        assert not risky, (view.name, risky)
    for mark in _MARKS.values():
        assert Content(mark).cell_length == 1
        assert east_asian_width(mark) in {"N", "Na"}


@pytest.mark.tui
async def test_session_values_reflow_on_resize() -> None:
    path = "/workspace/" + "project/" * 6 + "資料/sessions.db"
    label = "Database:  "
    note = SessionStatsCard(f"{label}{path}\n           Extra detail\nPlain")
    app = App()
    async with app.run_test(size=(60, 18)) as pilot:
        await app.mount(note)
        await pilot.pause()
        first, second, extra, plain = str(note.render()).splitlines()
        assert first.startswith(label)
        assert second.startswith(" " * len(label))
        assert first[len(label) :] + second.strip() == path
        assert extra == "           Extra detail"
        assert plain == "Plain"
        await pilot.resize_terminal(125, 30)
        await pilot.pause()
        assert str(note.render()).splitlines()[0] == label + path


def test_neutral_clipping_and_missing_plugin_label() -> None:
    assert _truncate_content(Content("long"), 1).plain == "…"
    shown, _ = render_unified_diff("abc", "xyz", max_lines=2)
    assert "· ctrl+o" in shown.plain
    summary = ReloadSummary(skills_count=0, agents_count=0, models_count=0, model="test")
    plugin = PluginInfo(name="plan", source="builtin", state="missing")
    assert "missing · plan" in reload_notice(summary, None, None, [plugin])


@pytest.mark.tui
async def test_child_approval_and_detail_markers() -> None:
    app = App()
    async with app.run_test() as pilot:
        approval = ApprovalRequest(
            id="a", agent="test", child_id="123456789", tool="test", arguments={}, reason="reason"
        )
        app.push_screen(ApprovalDialog(approval))
        await pilot.pause()
        assert "· child 12345678" in str(app.screen.query_one(".modal-title", Static).render())
        await pilot.press("escape")
        app.push_screen(PanelDetail("plan", "details"))
        await pilot.pause()
        assert "Plan  ·  Esc" in str(app.screen.query_one(".modal-title", Static).render())


@pytest.mark.tui
async def test_reasoning_card_uses_neutral_ellipsis() -> None:
    app = App()
    async with app.run_test():
        card = ReasoningCard()
        await app.mount(card)
        assert card.title == "Reasoning (streaming…)"
        assert ReasoningCard("ready").title == "Reasoning (5 chars)"
