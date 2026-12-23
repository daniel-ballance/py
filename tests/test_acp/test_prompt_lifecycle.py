"""ACP v2 rules for resent prompts, prompts that never start, and session setup."""

import asyncio

import pytest
from acp import RequestError
from ag_ui.core import EventType, RunFinishedEvent

from py_agent.core.session import LocalRuntime


def _prompt(thread, text, key=None):
    params = {"sessionId": thread, "prompt": [{"type": "text", "text": text}]}
    return params if key is None else {**params, "idempotencyKey": key}


async def _new(wire, root):
    return (await wire.rpc("session/new", cwd=str(root)))["sessionId"]


async def _error(wire, method, **params):
    return (await wire.response(await wire.send(method, **params)))["error"]


async def _submitted(wire, root, thread):
    """Return the user message IDs a fresh replay reports."""
    await wire.rpc("session/close", sessionId=thread)
    wire.updates.clear()
    request = {"sessionId": thread, "cwd": str(root)}
    await wire.rpc("session/resume", **request, replayFrom={"type": "start"})
    return [u["messageId"] for u in wire.updates if u["sessionUpdate"] == "user_message"]


@pytest.mark.integration
async def test_resent_prompt_runs_once_even_after_a_restart(tmp_path, agent):
    async with agent(tmp_path) as wire:
        thread = await _new(wire, tmp_path)
        first = await wire.rpc("session/prompt", **_prompt(thread, "wait here", "one"))
        assert await wire.rpc("session/prompt", **_prompt(thread, "wait here", "one")) == first
        await wire.send("session/cancel", sessionId=thread)
        assert (await wire.idle())["stopReason"] == "cancelled"
        second = await wire.rpc("session/prompt", **_prompt(thread, "hello", "two"))
        assert second != first
        assert (await wire.idle())["stopReason"] == "end_turn"
        wire.updates.clear()
        assert await wire.rpc("session/prompt", **_prompt(thread, "hello", "two")) == second
        assert wire.updates == []
    async with agent(tmp_path) as wire:
        await wire.rpc("session/resume", sessionId=thread, cwd=str(tmp_path))
        wire.updates.clear()
        assert await wire.rpc("session/prompt", **_prompt(thread, "hello", "two")) == second
        assert wire.updates == []
        other = await _new(wire, tmp_path)
        elsewhere = await wire.rpc("session/prompt", **_prompt(other, "hello", "two"))
        assert elsewhere != second
        assert (await wire.idle())["stopReason"] == "end_turn"
        assert (await _submitted(wire, tmp_path, thread)).count(second["messageId"]) == 1


@pytest.mark.integration
async def test_local_command_key_is_kept_while_the_session_is_open(tmp_path, agent):
    async with agent(tmp_path) as wire:
        thread = await _new(wire, tmp_path)
        first = await wire.rpc("session/prompt", **_prompt(thread, "/compact", "c"))
        await wire.idle()
        wire.updates.clear()
        assert await wire.rpc("session/prompt", **_prompt(thread, "/compact", "c")) == first
        assert wire.updates == []
        for key in ("", "x" * 256, 7):
            error = await _error(wire, "session/prompt", **_prompt(thread, "hello", key))
            assert error["code"] == -32602


@pytest.mark.integration
async def test_retry_on_a_new_connection_while_the_first_still_runs(tmp_path, agent):
    async with agent(tmp_path) as lost, agent(tmp_path) as wire:
        thread = await _new(lost, tmp_path)
        first = await lost.rpc("session/prompt", **_prompt(thread, "hello", "a"))
        await lost.idle()
        running = await lost.rpc("session/prompt", **_prompt(thread, "wait here", "b"))
        await wire.rpc("session/resume", sessionId=thread, cwd=str(tmp_path))
        assert await wire.rpc("session/prompt", **_prompt(thread, "hello", "a")) == first
        busy = await _error(wire, "session/prompt", **_prompt(thread, "wait here", "b"))
        assert busy["message"].startswith("Agent is already processing")
        await lost.send("session/cancel", sessionId=thread)
        await lost.idle()
        await lost.rpc("session/close", sessionId=thread)
        assert await wire.rpc("session/prompt", **_prompt(thread, "wait here", "b")) == running


@pytest.mark.parametrize("version", [1, 2])
async def test_prompt_that_never_starts_is_an_error_without_updates(
    tmp_path, agent, monkeypatch, version
):
    mode = {"next": "wait"}
    entered = asyncio.Event()

    async def stream(self, request):
        entered.set()
        if mode["next"] == "wait":
            await asyncio.sleep(60)
        if mode["next"] == "refuse":
            raise RequestError(-32000, "Sign in first.")
        if mode["next"] == "fail":
            msg = "private details"
            raise ValueError(msg)
        yield RunFinishedEvent(
            type=EventType.RUN_FINISHED, thread_id=request.thread_id, run_id="run"
        )

    monkeypatch.setattr(LocalRuntime, "run_stream", stream)
    async with agent(tmp_path, version) as wire:
        created = await wire.rpc("session/new", cwd=str(tmp_path), mcpServers=[])
        thread = created["sessionId"]
        wire.updates.clear()
        turn = await wire.send("session/prompt", **_prompt(thread, "hello", "k"))
        await asyncio.wait_for(entered.wait(), 5)
        await wire.send("session/cancel", sessionId=thread)
        reply = await wire.response(turn)
        if version == 1:
            assert reply["result"]["stopReason"] == "cancelled"
        else:
            assert reply["error"]["code"] == -32800
        mode["next"] = "fail"
        error = await _error(wire, "session/prompt", **_prompt(thread, "hello", "k"))
        assert error["code"] == -32603
        assert "ValueError" in error["message"]
        assert "private details" not in str(error)
        assert not any(u["sessionUpdate"] in ("user_message", "state_update") for u in wire.updates)
        mode["next"] = "refuse"
        error = await _error(wire, "session/prompt", **_prompt(thread, "hello", "k"))
        assert error["code"] == -32000
        mode["next"] = "finish"
        reply = await wire.rpc("session/prompt", **_prompt(thread, "hello", "k"))
        assert reply["stopReason" if version == 1 else "messageId"]


async def test_setup_values_py_cannot_honour_are_refused(tmp_path, agent):
    async with agent(tmp_path) as wire:
        prompt = {"mode": "append", "content": [{"type": "text", "text": "Be brief."}]}
        error = await _error(wire, "session/new", cwd=str(tmp_path), systemPrompt=prompt)
        assert error["code"] == -32602
        assert not (tmp_path / ".py").exists()
        thread = await _new(wire, tmp_path)
        fork = {"sessionId": thread, "cwd": str(tmp_path), "cursorId": "unknown"}
        assert (await _error(wire, "session/fork", **fork))["code"] == -32602
        await wire.rpc("session/prompt", **_prompt(thread, "hello"))
        await wire.idle()
        error = await _error(
            wire, "session/prompt", sessionId=thread, prompt=[{"type": "skill", "name": "x"}]
        )
        assert error["code"] == -32602


async def test_prompt_to_an_unknown_session_names_it(tmp_path, agent):
    async with agent(tmp_path) as wire:
        error = await _error(wire, "session/prompt", **_prompt("missing", "hello"))
        assert error["code"] == -32002
        assert error["data"] == {"sessionId": "missing"}


async def test_commands_carry_the_v2_type_and_empty_replay_is_marked(tmp_path, agent):
    async with agent(tmp_path) as wire:
        created = await wire.rpc("session/new", cwd=str(tmp_path))
        assert {c["type"] for c in created["availableCommands"]} == {"command"}
        thread = created["sessionId"]
        await wire.prompt(thread, "/compact")
        await wire.idle()
        assert await _submitted(wire, tmp_path, thread) == []
        assert wire.updates[0]["sessionUpdate"] == "replay_complete"
