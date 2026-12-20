"""The `py` process pauses the cyclic collector during startup and freezes what startup built."""

import atexit
import gc
import sys
from types import SimpleNamespace

import pytest

from py_agent.bootstrap import cli, gc_policy


@pytest.fixture
def collector():
    threshold = gc.get_threshold()
    enabled = gc.isenabled()
    yield
    atexit.unregister(gc.freeze)
    gc.unfreeze()
    gc.set_threshold(*threshold)
    if enabled:
        gc.enable()
    else:
        gc.disable()


def test_startup_pauses_then_freezes(collector, monkeypatch):
    registered = []
    monkeypatch.setattr(atexit, "register", registered.append)
    gc.enable()
    gc_policy.begin_startup()
    assert not gc.isenabled()
    assert registered == [gc.freeze]
    gc_policy.begin_startup()
    assert registered == [gc.freeze]
    gc_policy.finish_startup()
    assert gc.isenabled()
    assert gc.get_freeze_count() > 0
    assert gc.get_threshold()[0] == gc_policy.YOUNG_THRESHOLD
    frozen = gc.get_freeze_count()
    gc_policy.finish_startup()
    assert gc.get_freeze_count() == frozen


def test_main_owns_policy_only_without_argv(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "begin_startup", lambda: calls.append("begin"))
    monkeypatch.setattr(cli, "finish_startup", lambda: calls.append("finish"))
    assert cli.main(["--version"]) == 0
    assert calls == ["finish"]
    monkeypatch.setattr(sys, "argv", ["py", "--version"])
    assert cli.main() == 0
    assert calls == ["finish", "begin", "finish"]
    assert capsys.readouterr().out.strip()


def test_long_running_commands_resume_collection_first(monkeypatch, tmp_path):
    calls: list[object] = []

    async def target(*_args):
        return "thread", False

    async def headless(_runtime, **kwargs):
        calls.append(("headless", kwargs["prompt"]))
        return 0

    monkeypatch.setattr(cli, "finish_startup", lambda: calls.append("finish"))
    monkeypatch.setattr(cli, "LocalRuntime", lambda *_args, **_kwargs: "runtime")
    monkeypatch.setattr(cli, "resolve_session_target", target)
    monkeypatch.setattr(cli, "run_headless_command", headless)
    monkeypatch.setattr(cli, "create_http_app", lambda runtime: f"app:{runtime}")
    monkeypatch.setattr(
        cli, "uvicorn", SimpleNamespace(run=lambda app, **kw: calls.append((app, kw["port"])))
    )
    workspace = ["--trust", "-w", str(tmp_path)]
    assert cli.main([*workspace, "-p", "hi"]) == 0
    assert calls == ["finish", ("headless", "hi"), "finish"]
    calls.clear()
    assert cli.main([*workspace, "--serve", "--port", "9001"]) == 0
    assert calls == ["finish", ("app:runtime", 9001), "finish"]
