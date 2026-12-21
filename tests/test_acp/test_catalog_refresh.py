"""New ACP sessions can start a turn while live catalog discovery is outstanding."""

import asyncio
from types import SimpleNamespace

import pytest

from py_agent.interfaces.acp.config import Controls
from py_agent.interfaces.acp.session import Session
from py_agent.interfaces.acp.v1 import LegacyClient
from py_agent.protocol import ModelCatalogEntry, SessionInfo


def _entry(name: str) -> ModelCatalogEntry:
    return ModelCatalogEntry(
        spec=f"claude:{name}",
        provider="claude",
        model_id=name,
        reasoning_levels=["low", "high"],
        fast_supported=True,
    )


def _controls() -> Controls:
    info = SessionInfo(model="claude:a", thread_id="t", workspace="/", skills_count=0)
    return Controls.from_rows(info, [_entry("a"), _entry("b")], "claude")


@pytest.fixture
def client():
    return SimpleNamespace()


@pytest.fixture
def runtime():
    return SimpleNamespace(catalog=SimpleNamespace())


@pytest.mark.parametrize("legacy", [True, False])
async def test_refresh_preserves_selection_and_updates_wire_options(legacy, client, runtime):
    ready = asyncio.Event()
    updates = []

    async def send(session_id, update):
        assert session_id == "t"
        updates.append(update)

    async def listing():
        await ready.wait()
        return [_entry("a"), _entry("c"), _entry("x").model_copy(update={"spec": "x:x"})]

    client.session_update = send
    runtime.catalog.list_models = listing
    controls = _controls()
    session = Session(
        runtime, controls, LegacyClient(client) if legacy else client, forms=False, commands=[]
    )
    session.refresh_models("claude")
    controls.set_value("model", "claude:b")
    controls.set_value("reasoning", "high")
    controls.set_value("fastMode", value=True)
    ready.set()
    assert session.discovery is not None
    await session.discovery
    assert len(updates) == 1
    options = updates[0].config_options
    assert [option.current_value for option in options] == ["claude:b", "high", True]
    assert {o.value for o in options[0].options} == {"claude:a", "claude:b", "claude:c"}
    assert (options[0].id if legacy else options[0].config_id) == "model"
    assert not controls.refresh(await listing(), "claude")


async def test_failed_refresh_keeps_cache_and_close_cancels_discovery(runtime, client):
    started = asyncio.Event()
    closed = asyncio.Event()

    async def fail():
        raise OSError

    async def wait():
        started.set()
        await asyncio.Event().wait()

    async def close(*args):
        closed.set()

    runtime.catalog.list_models = fail
    runtime.__aexit__ = close
    session = Session(runtime, _controls(), client, forms=False, commands=[])
    session.refresh_models(None)
    assert session.discovery is not None
    await session.discovery
    assert list(session.controls.models) == ["claude:a", "claude:b"]
    runtime.catalog.list_models = wait
    session.refresh_models(None)
    await started.wait()
    await session.close()
    assert closed.is_set()
    assert session.discovery.cancelled()


def test_refresh_clamps_retired_controls():
    controls = _controls()
    controls.set_value("fastMode", value=True)
    changed = _entry("a").model_copy(update={"reasoning_levels": ["high"], "fast_supported": False})
    assert controls.refresh([changed], "claude")
    assert controls.effort == "high"
    assert controls.fast is None
