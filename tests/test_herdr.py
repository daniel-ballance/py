"""Lifecycle, disclosure boundaries and Herdr CLI contract."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from ag_ui.core import RunFinishedEvent, RunStartedEvent

from py_agent.config import PySettings
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.modals.busy_modal import BusySessionModal
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard
from py_agent.plugins import PluginContext, TuiActivity
from py_agent.plugins.builtin.herdr import HerdrPlugin, HerdrReporter, _resume
from py_agent.protocol import ModelCatalogEntry
from tests.pilot_helpers import wait_until
from tests.tui_runtime import ScriptedRuntime, finish_turn


def test_herdr_ignores_other_terminals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HERDR_ENV", raising=False)
    assert HerdrPlugin().tui_extension(PluginContext(PySettings())) is None
    activity = TuiActivity("idle", "x:y", None, "x:y", "low")
    assert not _resume(activity, ())
    assert not _resume(replace(activity, session_id="bad'id"), ())
    assert not _resume(replace(activity, session_id="x" * 8200), ())


async def test_herdr_missing_binary() -> None:
    reporter = HerdrReporter("/no/such/herdr", "w1:p1", ())
    reporter.update(TuiActivity("working", "x:y", None, "x:y", "low"))
    await reporter.close()


@pytest.mark.tui
async def test_herdr_lifecycle_and_subscription_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log, cli = tmp_path / "reports", tmp_path / "herdr"
    cli.write_text('#!/bin/sh\necho "$@" >> "${0%/*}/reports"\n')
    cli.chmod(0o700)
    monkeypatch.setenv("HERDR_ENV", "1")
    monkeypatch.setenv("HERDR_BIN_PATH", str(cli))
    monkeypatch.setenv("HERDR_PANE_ID", "w1:p1")
    monkeypatch.setenv("HERDR_SOCKET_PATH", str(tmp_path / "socket"))
    settings = PySettings(workspace=tmp_path, enabled_plugins=("herdr",), active_agent="helper")
    gate = asyncio.Event()
    runtime = ScriptedRuntime(
        gate=gate,
        events=[
            RunStartedEvent(thread_id="s-new-1", run_id="r"),
            RunFinishedEvent(thread_id="s-new-1", run_id="r"),
        ],
    )
    app = PyApp(runtime, settings)

    async def wait_report(value: str) -> None:
        await wait_until(
            pilot, lambda: log.exists() and value in log.read_text(), description=value
        )

    async with app.run_test() as pilot:
        await wait_report("--state idle")
        app._state.models_cache = [
            ModelCatalogEntry(
                spec="openai-codex:gpt-6.3-astra",
                provider="openai-codex",
                model_id="gpt-6.3-astra",
                reasoning_levels=["low", "xhigh"],
            )
        ]
        box = app.query_one(Composer)
        box.load_text("/model chatgpt:gpt-6.3-astra:xhigh")
        await pilot.press("enter")
        await pilot.pause()
        assert (
            str(app.query(SystemNoticeCard).last().render())
            == "Switched model to: chatgpt:gpt-6.3-astra"
        )
        await wait_report("--display-agent Py: chatgpt:gpt-6.3-astra")
        box.load_text("private prompt")
        await pilot.press("enter")
        await wait_report("--state working")
        await app.push_screen(BusySessionModal())
        await wait_report("--state blocked")
        await pilot.press("escape")
        await pilot.pause()
        gate.set()
        await finish_turn(app)
        await pilot.pause()
    output = log.read_text()
    assert "private prompt" not in output
    assert "--agent-session-id s-new-1 -- py --session=s-new-1" in output
    assert "--model=chatgpt:gpt-6.3-astra --reasoning=xhigh" in output
    assert "--agent=helper" in output
    assert "--clear-display-agent" in output
    assert output.splitlines()[-1].startswith("pane release-agent w1:p1")
    sequences = [int(line.split("--seq ")[1].split()[0]) for line in output.splitlines()]
    assert sequences == sorted(set(sequences))
    states = [
        line.split("--state ")[1].split()[0] for line in output.splitlines() if "--state " in line
    ]
    assert states[-4:] == ["working", "blocked", "working", "idle"]


async def test_unresponsive_herdr_is_reaped(tmp_path: Path) -> None:
    binary = tmp_path / "herdr"
    binary.write_text("#!/bin/sh\nexec /bin/sleep 10\n")
    binary.chmod(0o700)
    reporter = HerdrReporter(str(binary), "w1:p1", ())
    async with asyncio.timeout(3):
        await reporter._send("report-agent", "--state", "idle")
