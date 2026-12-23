"""An idle report hands the session back: the next prompt is taken at once, never refused."""

import asyncio
from types import SimpleNamespace

import pytest
from acp import RequestError
from acp.experimental.v2 import schema as acp
from ag_ui.core import EventType, RunFinishedEvent

from py_agent.interfaces.acp.config import Controls
from py_agent.interfaces.acp.session import Session
from py_agent.protocol import ModelCatalogEntry, SessionInfo

T3_BUSY_PREFIX = "Agent is already processing"


async def _finish(request):
    assert request.prompt
    yield RunFinishedEvent(type=EventType.RUN_FINISHED, thread_id="t", run_id="r")


@pytest.fixture
def client():
    return SimpleNamespace()


@pytest.fixture
def runtime():
    return SimpleNamespace(run_stream=_finish)


async def test_idle_takes_the_next_prompt_and_an_overlap_reads_as_busy_to_t3(client, runtime):
    """Prompt inside the update that reports each state: no client can answer sooner."""
    states: list[str] = []
    refusals: list[RequestError] = []
    row = ModelCatalogEntry(spec="claude:a", provider="claude", model_id="a")
    info = SessionInfo(model="claude:a", thread_id="t", workspace="/", skills_count=0)
    controls = Controls.from_rows(info, [row], "claude")
    session = Session(runtime, controls, client, forms=False, commands=[])

    async def update(session_id, update):
        assert session_id == "t"
        if not isinstance(update, acp.RunningSessionStateUpdate | acp.IdleSessionStateUpdate):
            return
        states.append(update.state)
        if len(states) > 2:
            return
        try:
            session.start([acp.TextContentBlock(text="next")])
        except RequestError as exc:
            refusals.append(exc)

    client.session_update = update
    _, first = session.start([acp.TextContentBlock(text="first")])
    assert (await first).stop_reason == "end_turn"
    assert session.task is not None
    assert session.task is not first
    assert (await session.task).stop_reason == "end_turn"
    assert states == ["running", "idle", "running", "idle"]
    [refusal] = refusals
    assert refusal.code == -32600
    assert str(refusal).startswith(T3_BUSY_PREFIX)


async def test_cancel_before_a_turn_starts_drops_the_prompt(client, runtime):
    row = ModelCatalogEntry(spec="claude:a", provider="claude", model_id="a")
    info = SessionInfo(model="claude:a", thread_id="t", workspace="/", skills_count=0)
    controls = Controls.from_rows(info, [row], "claude")
    updates = []

    async def update(_session_id, update):
        updates.append(update)

    client.session_update = update
    runtime.cancel = lambda _thread: None
    session = Session(runtime, controls, client, forms=False, commands=[])
    _, task = session.start([acp.TextContentBlock(text="first")])
    waiting = asyncio.create_task(session.submit([acp.TextContentBlock(text="held")]))
    session.cancel()
    assert (await task).stop_reason == "cancelled"
    assert updates == []
    assert await waiting
    assert session.task is not None
    assert (await session.task).stop_reason == "end_turn"
    assert [u.content[0].text for u in updates if isinstance(u, acp.UserMessageUpdate)] == ["held"]
