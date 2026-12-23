"""Exercise terminal decoding, composer remapping and conversation queue boundaries."""

import asyncio
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError
from pydantic_ai.messages import UserPromptPart
from pydantic_ai.models.function import FunctionModel
from textual import events
from textual._xterm_parser import XTermParser

from py_agent.bootstrap import cli
from py_agent.config import PySettings, load_settings
from py_agent.config.keybindings import DEQUEUE, EDITOR, FOLLOW, INTERRUPT, NEWLINE, SUBMIT
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.banner import WelcomeBanner
from py_agent.interfaces.tui.chrome.indicators import PendingQueueStrip, WorkingIndicator
from py_agent.interfaces.tui.input.file_index import FilePrompt
from py_agent.interfaces.tui.input.pending import PendingPrompt
from py_agent.interfaces.tui.input.steering import next_prompt
from py_agent.interfaces.tui.keys.terminal_keys import terminal_keys
from py_agent.interfaces.tui.session.selection import create_session_state
from py_agent.interfaces.tui.transcript.widgets import Composer, SystemNoticeCard


def test_legacy_and_extended_alt_enter():
    def decode(*chunks):
        parser = XTermParser()
        return [item for chunk in chunks for item in parser.feed(chunk)]

    original = decode("\x1b\r", "")[0].key
    with terminal_keys(MappingProxyType({})):
        assert decode("\x1b[13;3u")[0].key == "alt+enter"
    with terminal_keys():
        with terminal_keys():
            assert decode("\x1b\r")[0].key == "alt+enter"
        assert decode("\x1b", "\r")[0].key == "alt+enter"
        keys = decode("\r\x1b[13;3u\x1b[13;2u\x11\x1b[1;3A\x1b", "")
        assert [e.key for e in keys] == [
            "enter",
            "alt+enter",
            "shift+enter",
            "ctrl+q",
            "alt+up",
            "escape",
        ]
        (paste,) = decode("\x1b[200~one\r\ntwo\x1b[201~")
        assert isinstance(paste, events.Paste)
        assert paste.text == "one\r\ntwo"
    assert decode("\x1b\r", "")[0].key == original


def test_escape_after_textual_timeout_is_separate(monkeypatch):
    now = 0.0
    monkeypatch.setattr("textual._parser.get_time", lambda: now)
    with terminal_keys():
        parser = XTermParser()
        assert not list(parser.feed("\x1b"))
        now += 600
        escape, enter = [*parser.tick(), *parser.feed("\r")]
        assert isinstance(escape, events.Key)
        assert escape.key == "escape"
        assert isinstance(enter, events.Key)
        assert enter.key == "enter"


def test_interactive_terminal_key_lifetime(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("PY_HOME", str(tmp_path))
    config = tmp_path / "config.toml"
    config.write_text('[keybindings]\n"app.message.followUp"="alt+oops"\n')
    assert cli.main(["--no-trust", "-w", str(tmp_path)]) == 1
    assert capsys.readouterr().err == (
        "Error: keybindings: Unknown key 'alt+oops'. Try alt+enter, ctrl+q or f2.\n"
    )
    config.unlink()

    def check_decoder(self):
        key = next(iter(XTermParser().feed("\x1b\r")))
        assert isinstance(key, events.Key)
        assert key.key == "alt+enter"
        return "active"

    monkeypatch.setattr(PyApp, "run", check_decoder)
    assert cli.main(["--no-trust", "-w", str(tmp_path)]) == 0
    assert "active" in capsys.readouterr().out


def test_queue_configuration_layers(tmp_path: Path, monkeypatch):
    config = tmp_path / "global.toml"
    config.write_text(
        'steering_mode="all"\n[keybindings]\n"app.message.followUp"=["Ctrl+Q","ALT+Return"]\n'
    )
    project = tmp_path / ".py/config.toml"
    project.parent.mkdir()
    project.write_text('follow_up_mode="all"\n[keybindings]\n"app.message.dequeue"="F4"\n')
    settings = load_settings(workspace=tmp_path, global_config=config, project_trusted=True)
    assert settings.steering_mode == settings.follow_up_mode == "all"
    assert settings.keybindings[FOLLOW] == ("ctrl+q", "alt+enter")
    assert settings.keybindings[DEQUEUE] == ("f4",)
    monkeypatch.setenv("PY_STEERING_MODE", "one-at-a-time")
    assert load_settings(workspace=tmp_path, global_config=config).steering_mode == "one-at-a-time"


def test_invalid_queue_bindings_are_rejected():
    for bindings, error in (
        ({"no.action": "f2"}, "Unknown keybinding action"),
        ({FOLLOW: "alt+bogus"}, "Unknown key"),
        ({FOLLOW: "ctrl+ctrl+a"}, "Unknown key"),
        ({FOLLOW: "ctrl+l"}, "assigned"),
        ({DEQUEUE: "alt+enter"}, "bound to both"),
        ({FOLLOW: [1]}, "key or list"),
        ({SUBMIT: []}, "need at least"),
        ([], "dictionary"),
    ):
        with pytest.raises(ValidationError, match=error):
            PySettings.model_validate({"keybindings": bindings})
    with pytest.raises(ValidationError, match="dictionary"):
        PySettings.model_validate({"keybindings": False})
    for field in ("steering_mode", "follow_up_mode"):
        with pytest.raises(ValidationError, match=field):
            PySettings.model_validate({field: "batch"})


@pytest.mark.tui
async def test_remapped_queue_and_interrupt_restore_draft(tmp_path: Path):
    started = asyncio.Event()

    async def stream(messages, info):
        started.set()
        await asyncio.sleep(30)
        yield "unreachable"

    bindings = {
        SUBMIT: "f2",
        FOLLOW: ["f3", "ctrl+q"],
        DEQUEUE: "f4",
        NEWLINE: "f5",
        INTERRUPT: "f6",
        EDITOR: [],
    }
    settings = PySettings.model_validate({"workspace": tmp_path, "keybindings": bindings})
    app = PyApp(LocalRuntime(settings, model=FunctionModel(stream_function=stream)), settings)
    async with app.run_test(size=(110, 35)) as pilot:
        composer = app.query_one(Composer)
        assert "F2 send" in str(composer.placeholder)
        assert "F5 newline" in str(composer.placeholder)
        assert "f6 interrupt" in str(app.query_one(WelcomeBanner).content)
        assert "ctrl+g editor" not in str(app.query_one(WelcomeBanner).content)
        composer.load_text("/hotkeys")
        await pilot.press("f2")
        notice = str(app.query(SystemNoticeCard).last().render())
        assert "F3 / Ctrl+Q" in notice
        assert "Alt+Enter" not in notice
        composer.load_text("start")
        await pilot.press("f2")
        await asyncio.wait_for(started.wait(), 3)
        assert "F2 steer · F3 follow-up · F6 stop" in str(composer.placeholder)
        assert app.query_one(WorkingIndicator).interrupt_key == "f6"
        composer.load_text("first")
        await pilot.press("alt+enter")
        assert composer.text == "first"
        await pilot.press("f2")
        payload = "a\nb\nc\nd\ne"
        composer.post_message(events.Paste(payload))
        await pilot.pause()
        assert "[paste #" in composer.text
        await pilot.press("f3")
        assert "f4 to edit" in str(app.query_one(PendingQueueStrip).content)
        await pilot.press("f4")
        assert composer.text == f"first\n\n{payload}"
        assert composer.cursor_location == composer.document.end
        composer.load_text("a")
        await pilot.press("f2")
        composer.load_text("b")
        await pilot.press("f2")
        composer.load_text("later")
        await pilot.press("ctrl+q")
        composer.load_text("draft ")
        await pilot.press("f6")
        assert composer.text == "a\n\nb\n\nlater\n\ndraft "
        assert app._turn_state.pending_steers == 0


@pytest.mark.tui
@pytest.mark.parametrize("mode", ["one-at-a-time", "all"])
async def test_followup_boundaries(tmp_path: Path, mode):
    ready, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def stream(messages, info):
        requests.append([p.content for p in messages[-1].parts if isinstance(p, UserPromptPart)])
        ready.set()
        await release.wait()
        yield "done"

    settings = PySettings(
        workspace=tmp_path, enabled_plugins=(), follow_up_mode=mode, project_trusted=True
    )
    app = PyApp(LocalRuntime(settings, model=FunctionModel(stream_function=stream)), settings)
    async with app.run_test() as pilot:
        composer = app.query_one(Composer)
        composer.load_text("first")
        await pilot.press("enter")
        await asyncio.wait_for(ready.wait(), 3)
        for text, key in (("one", "alt+enter"), ("two", "ctrl+q")):
            composer.load_text(text)
            await pilot.press(key)
        assert requests == [["first"]]
        release.set()
        expected = [["one"], ["two"]] if mode == "one-at-a-time" else [["one\n\ntwo"]]
        async with asyncio.timeout(5):
            while app._turn_state.is_active or app._queued_prompts:
                await pilot.pause()
        assert requests == [["first"], *expected]
        assert app._turn_state.completed_turns == len(requests)


def test_late_steers_precede_file_followups():
    settings = PySettings(steering_mode="all", follow_up_mode="all")
    state = create_session_state(settings, "t")
    state.queued_prompts.extend(
        [
            PendingPrompt("a", "a"),
            PendingPrompt("b", "b"),
            PendingPrompt(FilePrompt("see @a", ("a",)), "see @a"),
            PendingPrompt(FilePrompt("and @b", ("b", "a")), "and @b"),
        ]
    )
    state.missed_steers = 2
    assert next_prompt(state, settings) == ("a\n\nb", "a\n\nb")
    assert state.missed_steers == 0
    assert next_prompt(state, settings) == (
        FilePrompt("see @a\n\nand @b", ("a", "b")),
        "see @a\n\nand @b",
    )
