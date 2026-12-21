"""Pilot coverage for job control and session picker keys."""

import os

import pytest
from pydantic_ai.models.test import TestModel as LocalModel
from textual.widgets import Input, OptionList, Static

from py_agent.config import PySettings
from py_agent.config.keybindings import DEFAULTS
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard
from py_agent.protocol import ConcurrentRunError, SessionSummary


def _app(tmp_path, keys):
    settings = PySettings.model_validate(
        {"workspace": tmp_path, "enabled_plugins": (), "keybindings": keys}
    )
    return PyApp(LocalRuntime(settings, model=LocalModel()), settings)


@pytest.mark.tui
async def test_optional_suspend_help(tmp_path):
    app = _app(tmp_path, {})
    async with app.run_test() as pilot:
        app.query_one(Composer).load_text("/hotkeys")
        await pilot.press("enter")
        help_text = str(app.query(SystemNoticeCard).last().render())
        assert "Unbound (optional)" in help_text
        assert '"app.suspend" = "f8" under [keybindings]' in help_text
        assert "requires shell job control" in help_text


@pytest.mark.tui
async def test_suspend_binding(tmp_path, monkeypatch):
    assert DEFAULTS["app.suspend"] == ()
    app = _app(tmp_path, {"app.suspend": "f8"})
    calls = []
    monkeypatch.setattr(app, "action_suspend_process", lambda: calls.append("stop"))
    monkeypatch.setattr(app, "notify", calls.append)
    async with app.run_test() as pilot:
        await pilot.press("a", "ctrl+z")
        assert not app.query_one(Composer).text
        assert not calls
        await pilot.press("f8")
        assert calls == ["Suspend unavailable: no shell job control."]
        monkeypatch.setattr(type(app), "is_headless", False)
        monkeypatch.setattr(os, "tcgetpgrp", lambda _: os.getpgrp())
        monkeypatch.setattr(os, "getsid", lambda _: os.getpgrp() + 1)
        await pilot.press("f8")
        assert calls[-1] == "stop"

        def disconnected(_fd):
            raise OSError

        monkeypatch.setattr(os, "tcgetpgrp", disconnected)
        await pilot.press("f8")
        assert calls[-1] == "Suspend unavailable: no shell job control."


@pytest.mark.tui
@pytest.mark.parametrize(("toggle", "delete"), [("ctrl+p", "ctrl+backspace"), ("f6", "f7")])
async def test_session_shortcuts(tmp_path, monkeypatch, toggle, delete):
    keys = {"app.session.resume": "f3"}
    if toggle == "f6":
        keys.update({"app.session.togglePath": toggle, "app.session.deleteNoninvasive": delete})
    app = _app(tmp_path, keys)
    sessions = [SessionSummary(thread_id=name, run_count=1) for name in ("alpha", "beta")]
    deleted = []

    async def remove(thread):
        deleted.append(thread)
        if len(deleted) == 1:
            raise ConcurrentRunError
        return True

    async def list_sessions():
        return sessions

    async with app.run_test(size=(60, 18)) as pilot:
        monkeypatch.setattr(app.runtime, "list_sessions", list_sessions)
        monkeypatch.setattr(app.runtime.catalog, "delete_session", remove)
        await pilot.press("f3", "down")
        options = app.screen.query_one(OptionList)
        search = app.screen.query_one(Input)
        if toggle == "f6":
            await pilot.press("ctrl+p", "ctrl+backspace")
            assert "F6 path" in str(app.screen.query_one(".modal-hint", Static).content)
        title = app.screen.query_one("#session-title", Static)
        assert "Runtime workspace" not in str(title.content)
        await pilot.press(toggle)
        assert options.highlighted == 1
        assert str(title.content).count(f"Runtime workspace: {tmp_path}") == 1
        assert options.size.height >= 2
        for index in range(2):
            assert str(tmp_path) not in str(options.get_option_at_index(index).prompt)
        await pilot.press(toggle, "b", delete)
        assert "Runtime workspace" not in str(title.content)
        assert not search.value
        assert not deleted
        await pilot.press("down", delete)
        assert "That session is busy" in str(
            app.screen.query_one("#session-status", Static).content
        )
        await pilot.press(delete)
        assert deleted == ["beta", "beta"]
        assert options.option_count == 1
