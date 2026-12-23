"""ACP v2 holds prompts sent during a turn and runs them in order."""

import asyncio

import pytest
from ag_ui.core import EventType, RunFinishedEvent

from py_agent.core.session import LocalRuntime

pytestmark = pytest.mark.integration


async def _new(wire, root):
    thread = (await wire.rpc("session/new", cwd=str(root), mcpServers=[]))["sessionId"]
    wire.updates.clear()
    return thread


def _ask(thread):
    return {"sessionId": thread, "prompt": [{"type": "text", "text": "ask me"}]}


async def _send(wire, thread, text, **extra):
    prompt = [{"type": "text", "text": text}]
    return await wire.send("session/prompt", sessionId=thread, prompt=prompt, **extra)


async def _collect(wire, keys, idles):
    """Read frames until every request is answered and enough turns have ended."""
    replies = {}
    while len(replies) < len(keys) or _states(wire).count("idle") < idles:
        frame = await wire.read()
        if frame.get("id") in keys:
            replies[frame["id"]] = frame
    return [replies[key] for key in keys]


def _states(wire):
    return [u["state"] for u in wire.updates if u["sessionUpdate"] == "state_update"]


def _submitted(wire):
    return [u["content"][0]["text"] for u in wire.updates if u["sessionUpdate"] == "user_message"]


async def test_held_prompts_run_in_order(tmp_path, agent):
    async with agent(tmp_path) as wire:
        thread = await _new(wire, tmp_path)
        await wire.rpc("session/prompt", **_ask(thread))
        form = await wire.until("elicitation/create")
        held = [await _send(wire, thread, text) for text in ("second", "/compact", "fourth")]
        await wire.rpc("session/list", cwd=str(tmp_path))
        assert _submitted(wire) == ["ask me"]
        await wire.write({"id": form["id"], "result": {"action": "decline"}})
        replies = await _collect(wire, held, 4)
        assert _submitted(wire) == ["ask me", "second", "/compact", "fourth"]
        ids = [u["messageId"] for u in wire.updates if u["sessionUpdate"] == "user_message"]
        assert [reply["result"]["messageId"] for reply in replies] == ids[1:]
        states = [state for state in _states(wire) if state != "requires_action"]
        assert states == ["running", "running", "idle", *["running", "idle"] * 3]


@pytest.mark.parametrize("method", ["session/cancel", "session/close"])
async def test_cancel_and_close_drop_held_prompts(tmp_path, agent, method):
    async with agent(tmp_path) as wire:
        thread = await _new(wire, tmp_path)
        await wire.rpc("session/prompt", **_ask(thread))
        await wire.until("elicitation/create")
        held = [await _send(wire, thread, text, idempotencyKey=text) for text in ("b", "c")]
        await wire.send(method, sessionId=thread)
        replies = await _collect(wire, held, 1)
        assert [reply["error"]["code"] for reply in replies] == [-32800, -32800]
        assert _submitted(wire) == ["ask me"]
        if method == "session/cancel":
            retry = await _send(wire, thread, "b", idempotencyKey="b")
            (reply,) = await _collect(wire, [retry], 2)
            assert reply["result"]["messageId"]
            assert _submitted(wire) == ["ask me", "b"]


async def test_prompt_sent_after_cancel_waits_for_the_cancelled_turn(tmp_path, agent):
    async with agent(tmp_path) as wire:
        thread = await _new(wire, tmp_path)
        first = await _send(wire, thread, "wait here")
        await wire.response(first)
        await wire.send("session/cancel", sessionId=thread)
        after = await _send(wire, thread, "next")
        (reply,) = await _collect(wire, [after], 2)
        assert "result" in reply
        reasons = [u["stopReason"] for u in wire.updates if u.get("state") == "idle"]
        assert reasons == ["cancelled", "end_turn"]
        assert _states(wire) == ["running", "idle", "running", "idle"]


async def test_one_held_prompt_can_be_withdrawn_and_a_keyed_retry_joins_it(tmp_path, agent):
    async with agent(tmp_path) as wire:
        thread = await _new(wire, tmp_path)
        await wire.rpc("session/prompt", **_ask(thread))
        form = await wire.until("elicitation/create")
        dropped = [await _send(wire, thread, "drop", idempotencyKey="d") for _ in range(2)]
        kept = [await _send(wire, thread, "keep", idempotencyKey="k") for _ in range(2)]
        await wire.rpc("session/list", cwd=str(tmp_path))
        await wire.write({"method": "$/cancel_request", "params": {"requestId": dropped[0]}})
        replies = await _collect(wire, dropped, 0)
        assert [reply["error"]["code"] for reply in replies] == [-32800, -32800]
        await wire.write({"id": form["id"], "result": {"action": "decline"}})
        first, second = await _collect(wire, kept, 2)
        assert first["result"] == second["result"]
        assert _submitted(wire) == ["ask me", "keep"]


async def test_withdrawing_a_starting_prompt_runs_the_one_held_behind_it(
    tmp_path, agent, monkeypatch
):
    entered = asyncio.Event()

    async def stream(self, request):
        if not entered.is_set():
            entered.set()
            await asyncio.sleep(60)
        yield RunFinishedEvent(
            type=EventType.RUN_FINISHED, thread_id=request.thread_id, run_id="run"
        )

    monkeypatch.setattr(LocalRuntime, "run_stream", stream)
    async with agent(tmp_path) as wire:
        thread = await _new(wire, tmp_path)
        starting = await _send(wire, thread, "starting")
        await asyncio.wait_for(entered.wait(), 5)
        held = await _send(wire, thread, "held")
        await wire.rpc("session/list", cwd=str(tmp_path))
        await wire.write({"method": "$/cancel_request", "params": {"requestId": starting}})
        dropped, kept = await _collect(wire, [starting, held], 1)
        assert dropped["error"]["code"] == -32800
        assert kept["result"]["messageId"]
        assert _submitted(wire) == ["held"]
        assert _states(wire) == ["running", "idle"]


async def test_invalid_prompt_is_refused_while_busy_and_v1_still_reports_busy(tmp_path, agent):
    async with agent(tmp_path) as wire:
        thread = await _new(wire, tmp_path)
        await wire.response(await _send(wire, thread, "wait here"))
        error = (await wire.response(await _send(wire, thread, " ")))["error"]
        assert error["code"] == -32602
    async with agent(tmp_path, 1) as wire:
        thread = await _new(wire, tmp_path)
        turn = await _send(wire, thread, "wait here")
        error = (await wire.response(await _send(wire, thread, "overlap")))["error"]
        assert error["code"] == -32600
        assert error["message"].startswith("Agent is already processing")
        await wire.send("session/cancel", sessionId=thread)
        assert (await wire.response(turn))["result"]["stopReason"] == "cancelled"
