"""ACP v1 & v2 cross-process busy admission, compact, fork-while-busy, and delete tests."""

from __future__ import annotations

from pathlib import Path

from py_agent.interfaces.acp.session import BUSY


async def test_acp_v2_busy_admission_compact_fork_and_delete(tmp_path: Path, agent) -> None:
    async with agent(tmp_path, 2) as wire1, agent(tmp_path, 2) as wire2:
        thread = (await wire1.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        await wire1.prompt(thread, "seed turn")
        assert (await wire1.idle())["stopReason"] == "end_turn"
        await wire2.rpc("session/resume", cwd=str(tmp_path), sessionId=thread)

        wire1.updates.clear()
        await wire1.prompt(thread, "wait here")
        while not any(u.get("state") == "running" for u in wire1.updates):
            await wire1.until("session/update")

        wire2.updates.clear()
        busy_prompt = await wire2.send(
            "session/prompt", sessionId=thread, prompt=[{"type": "text", "text": "collide"}]
        )
        err = (await wire2.response(busy_prompt))["error"]
        assert err["code"] == -32600
        assert err["message"] == BUSY
        assert wire2.updates == []

        busy_compact = await wire2.send(
            "session/prompt", sessionId=thread, prompt=[{"type": "text", "text": "/compact"}]
        )
        c_err = (await wire2.response(busy_compact))["error"]
        assert c_err["code"] == -32600
        assert c_err["message"] == BUSY
        assert wire2.updates == []

        busy_delete = await wire2.send("session/delete", sessionId=thread)
        d_err = (await wire2.response(busy_delete))["error"]
        assert d_err["code"] == -32600
        assert d_err["message"] == BUSY

        forked = await wire2.rpc("session/fork", cwd=str(tmp_path), sessionId=thread)
        assert forked["sessionId"] != thread
        await wire2.prompt(forked["sessionId"], "hello child")
        assert (await wire2.idle())["stopReason"] == "end_turn"

        await wire1.send("session/cancel", sessionId=thread)
        assert (await wire1.idle())["stopReason"] == "cancelled"


async def test_acp_v1_busy_and_unsettled_fork_and_unopened_delete(tmp_path: Path, agent) -> None:
    async with agent(tmp_path, 2) as wire_a, agent(tmp_path, 1) as wire_v1:
        fresh = (await wire_a.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        wire_a.updates.clear()
        await wire_a.prompt(fresh, "wait here")
        while not any(u.get("state") == "running" for u in wire_a.updates):
            await wire_a.until("session/update")

        f_err = (
            await wire_a.response(
                await wire_a.send("session/fork", cwd=str(tmp_path), sessionId=fresh)
            )
        )["error"]
        assert f_err["code"] == -32602
        await wire_a.send("session/cancel", sessionId=fresh)
        assert (await wire_a.idle())["stopReason"] == "cancelled"

        thread2 = (await wire_a.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        await wire_a.prompt(thread2, "seed v1")
        assert (await wire_a.idle())["stopReason"] == "end_turn"
        await wire_v1.rpc("session/resume", cwd=str(tmp_path), sessionId=thread2, mcpServers=[])

        wire_a.updates.clear()
        await wire_a.prompt(thread2, "wait here")
        while not any(u.get("state") == "running" for u in wire_a.updates):
            await wire_a.until("session/update")

        v1_err = (
            await wire_v1.response(
                await wire_v1.send(
                    "session/prompt",
                    sessionId=thread2,
                    prompt=[{"type": "text", "text": "collide v1"}],
                )
            )
        )["error"]
        assert v1_err["code"] == -32600
        assert v1_err["message"] == BUSY
        await wire_a.send("session/cancel", sessionId=thread2)
        assert (await wire_a.idle())["stopReason"] == "cancelled"

    async with agent(tmp_path, 2) as wire1, agent(tmp_path, 2) as wire2:
        thread = (await wire1.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        await wire1.prompt(thread, "seed")
        assert (await wire1.idle())["stopReason"] == "end_turn"
        wire1.updates.clear()
        await wire1.prompt(thread, "wait here")
        while not any(u.get("state") == "running" for u in wire1.updates):
            await wire1.until("session/update")
        await wire2.rpc("session/list", cwd=str(tmp_path))
        err = (await wire2.response(await wire2.send("session/delete", sessionId=thread)))["error"]
        assert err["code"] == -32600
        assert err["message"] == BUSY
        await wire1.send("session/cancel", sessionId=thread)
        assert (await wire1.idle())["stopReason"] == "cancelled"
        await wire2.rpc("session/delete", sessionId=thread)
