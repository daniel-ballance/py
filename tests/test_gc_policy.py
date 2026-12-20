"""The `py` process pauses the cyclic collector during startup and freezes what startup built."""

import atexit
import gc
import sys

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
