"""Handle interrupted streams and unavailable or invalid client replies."""

import asyncio
from types import SimpleNamespace

import pytest
from acp import RequestError
from acp.experimental.v2 import schema as acp
from ag_ui.core import (
    CustomEvent,
    Interrupt,
    RunFinishedEvent,
    RunFinishedInterruptOutcome,
    ToolCallStartEvent,
)

from py_agent.core.session import LocalRuntime
from py_agent.interfaces.acp.interaction import interact
from py_agent.interfaces.acp.v1 import LegacyClient
from py_agent.protocol import EVENT_APPROVAL, EVENT_QUESTION


@pytest.mark.parametrize("remember", [True, False])
async def test_permission_persistence_and_client_errors(tmp_path, agent, remember):
    async with agent(tmp_path) as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        await wire.prompt(thread, "write something")
        request = await wire.until("session/request_permission")
        if remember:
            assert "remember" in {o["optionId"] for o in request["params"]["options"]}
            reply = {"result": {"outcome": {"outcome": "selected", "optionId": "remember"}}}
        else:
            reply = {"error": {"code": -32601, "message": "No interactive client"}}
        await wire.write({"id": request["id"], **reply})
        assert (await wire.idle())["stopReason"] == "end_turn"
        path = tmp_path / "out.txt"
        assert path.exists() is remember
        if remember:
            path.unlink()
            await wire.prompt(thread, "write something")
            assert (await wire.idle())["stopReason"] == "end_turn"
            assert path.read_text() == "sample"


@pytest.mark.parametrize(
    "reply",
    [
        {"error": {"code": -32601, "message": "unsupported"}},
        {"result": {"action": "decline"}},
        {"result": {"action": "accept", "content": {"Other": "Blue"}}},
        {"result": {"action": "accept", "content": {"Color": "Purple"}}},
    ],
)
async def test_unanswered_questions_do_not_stall_turn(tmp_path, agent, reply):
    async with agent(tmp_path) as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        await wire.prompt(thread, "ask me")
        request = await wire.until("elicitation/create")
        await wire.write({"id": request["id"], **reply})
        assert (await wire.idle())["stopReason"] == "end_turn"
        assert not any("Purple" in u.get("rawOutput", "") for u in wire.updates)


class Capture:
    def __init__(self):
        self.updates = []
        self.replies = []

    async def answer_question(self, thread_id, reply):
        assert thread_id == "s"
        self.replies.append(reply)

    async def session_update(self, session_id, update):
        assert session_id == "s"
        self.updates.append(update)

    async def create_elicitation(self, message, mode, *, session_id, requested_schema):
        assert message
        assert (mode, session_id) == ("form", "s")
        choices = requested_schema.properties["Colors"]
        assert choices.min_items == 1
        assert [item.const for item in choices.items.any_of] == ["Red", "Blue"]
        return acp.AcceptElicitationResponse(content={"Colors": ["Red", "Blue"]})


@pytest.fixture
def capture():
    return Capture()


@pytest.fixture
def sink(capture):
    return SimpleNamespace(catalog=capture)


async def test_multi_select_and_missing_reply_channel(capture, sink):
    event = CustomEvent(
        name=EVENT_QUESTION,
        value={
            "id": "q",
            "questions": [
                {
                    "header": "Colors",
                    "question": "Which colors?",
                    "multi_select": True,
                    "options": [{"label": "Red"}, {"label": "Blue"}],
                }
            ],
        },
    )
    await interact(capture, sink, "s", event, forms=True)
    assert capture.replies[0].answers == {"Colors": ["Red", "Blue"]}
    assert [item.state for item in capture.updates] == ["requires_action", "running"]
    await interact(capture, sink, "s", CustomEvent(name="unrelated", value=None), forms=True)
    assert len(capture.updates) == 2
    with pytest.raises(RuntimeError, match="No interactive reply"):
        await interact(capture, sink, "s", CustomEvent(name=EVENT_APPROVAL, value={}), forms=True)


async def test_v1_cancelled_tool_plan_removal_and_unknown_elicitation(capture):
    legacy = LegacyClient(capture)
    await legacy.session_update(
        "s", acp.SessionToolCallUpdate(tool_call_id="call", status="cancelled")
    )
    await legacy.session_update("s", acp.SessionPlanRemovedUpdate(plan_id="plan"))
    call, plan = capture.updates
    assert call.status == "failed"
    assert plan.entries == []
    with pytest.raises(RequestError) as error:
        await legacy.create_elicitation(
            "sign in",
            "url",
            session_id="s",
            requested_schema=acp.ElicitationSchema(type="object", properties={}),
        )
    assert error.value.code == -32601


@pytest.mark.parametrize("outcome", ["missing", "interrupt", "cancelled"])
async def test_unfinished_runtime_work(tmp_path, agent, monkeypatch, outcome):
    async def interrupted(self, request):
        yield ToolCallStartEvent(tool_call_id="pending", tool_call_name="read_file")
        if outcome == "cancelled":
            raise asyncio.CancelledError
        if outcome == "interrupt":
            yield RunFinishedEvent(
                thread_id=request.thread_id,
                run_id="run",
                outcome=RunFinishedInterruptOutcome(
                    interrupts=[Interrupt(id="1", reason="paused")]
                ),
            )

    monkeypatch.setattr(LocalRuntime, "run_stream", interrupted)
    async with agent(tmp_path) as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        await wire.prompt(thread, "hello")
        idle = await wire.idle()
        assert idle["stopReason"] == ("cancelled" if outcome == "cancelled" else "error")
        assert wire.updates[-2]["toolCallId"] == "pending"
        assert wire.updates[-2]["status"] == ("cancelled" if outcome == "cancelled" else "failed")
