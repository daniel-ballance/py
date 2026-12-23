"""ACP protocol behavior over stdio and local streams."""

import pytest

from py_agent.bootstrap.cli import main
from py_agent.config import PySettings


def test_invalid_cli_combinations(capsys):
    for flags in (
        ["--serve"],
        ["--connect", "http://localhost"],
        ["-p", "hi"],
        ["--sessions"],
        ["--resume"],
    ):
        assert main(["--acp", *flags]) == 2
        assert not capsys.readouterr().out


@pytest.mark.parametrize("version", [1, 2])
async def test_t3_native_fast_toggle(tmp_path, agent, version):
    async with agent(tmp_path, version) as wire:
        session = await wire.rpc("session/new", cwd=str(tmp_path), mcpServers=[])
        key = "configId" if version == 2 else "id"
        (speed,) = [opt for opt in session["configOptions"] if opt["type"] == "boolean"]
        assert speed[key] == "fastMode"
        assert speed["name"] == "Fast"
        assert speed["currentValue"] is False
        for enabled in (True, False):
            result = await wire.rpc(
                "session/set_config_option",
                sessionId=session["sessionId"],
                configId="fastMode",
                type="boolean",
                value=enabled,
            )
            assert {**speed, "currentValue": enabled} in result["configOptions"]


@pytest.mark.integration
async def test_t3_setup_prompt_controls_restart_and_replay(tmp_path, agent):
    root = tmp_path / "project"
    (root / ".py").mkdir(parents=True)
    (root / ".py/config.toml").write_text("invalid TOML")
    args = {
        "cwd": str(root),
        "mcpServers": [{"type": "stdio", "name": "tools", "command": "unused"}],
    }
    async with agent(tmp_path, external=True) as wire:
        created = await wire.rpc("session/new", **args)
        thread = created["sessionId"]
        assert [c["category"] for c in created["configOptions"]] == [
            "model",
            "thought_level",
            "model_config",
        ]
        assert wire.updates[0]["availableCommands"][0]["name"] == "compact"
        for key, value in (("model", "sample:b"), ("reasoning", "high")):
            result = await wire.rpc(
                "session/set_config_option", sessionId=thread, configId=key, type="id", value=value
            )
            options = {c["configId"]: c["currentValue"] for c in result["configOptions"]}
            assert options[key] == value
        response = await wire.prompt(thread, "hello")
        idle = await wire.idle()
        assert idle["stopReason"] == "end_turn"
        assert idle["usage"]["totalTokens"] > 0
        assert wire.updates[1]["messageId"] == response["messageId"]
        assert (
            "".join(
                item["content"]["text"]
                for item in wire.updates
                if item["sessionUpdate"] == "agent_message_chunk"
            )
            == "b answer"
        )
        assert PySettings(workspace=root).resolved_session_db.is_file()
        assert sorted(path.name for path in (root / ".py").iterdir()) == ["config.toml"]
        assert not (tmp_path / ".py").exists()
    async with agent(tmp_path) as wire:
        listed = await wire.rpc("session/list", cwd=str(root))
        assert listed["sessions"][0]["sessionId"] == thread
        await wire.rpc("session/resume", **args, sessionId=thread, replayFrom={"type": "start"})
        assert wire.updates[0]["messageId"] == response["messageId"]
        assert wire.updates[1]["content"][0]["text"] == "b answer"
        assert [u["sessionUpdate"] for u in wire.updates[2:]] == [
            "replay_complete",
            "state_update",
            "available_commands_update",
        ]
        assert wire.updates[3]["state"] == "idle"
        fork = await wire.rpc("session/fork", **args, sessionId=thread)
        assert fork["sessionId"] != thread
        await wire.rpc("session/close", sessionId=fork["sessionId"])
        await wire.rpc("session/delete", sessionId=fork["sessionId"])
        rows = (await wire.rpc("session/list", cwd=str(root)))["sessions"]
        assert [row["sessionId"] for row in rows] == [thread]
        await wire.rpc("session/close", sessionId=thread)
        wire.updates.clear()
        await wire.rpc("session/resume", **args, sessionId=thread)
        assert [u["sessionUpdate"] for u in wire.updates] == [
            "state_update",
            "available_commands_update",
        ]
        await wire.rpc("session/delete", sessionId=thread)
        assert not (await wire.rpc("session/list", cwd=str(root)))["sessions"]


@pytest.mark.integration
async def test_questions_denial_and_plans(tmp_path, agent):
    async with agent(tmp_path) as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        await wire.prompt(thread, "ask me")
        form = await wire.until("elicitation/create")
        assert form["params"]["requestedSchema"]["required"] == ["Color"]
        await wire.write(
            {"id": form["id"], "result": {"action": "accept", "content": {"Color": "Blue"}}}
        )
        assert (await wire.idle())["stopReason"] == "end_turn"
        assert any("Blue" in u.get("rawOutput", "") for u in wire.updates)
        await wire.prompt(thread, "write something")
        request = await wire.until("session/request_permission")
        tool = request["params"]["subject"]["toolCall"]
        assert tool["kind"] == "edit"
        assert tool["locations"] == [{"path": str(tmp_path / "out.txt")}]
        await wire.write(
            {
                "id": request["id"],
                "result": {"outcome": {"outcome": "selected", "optionId": "deny"}},
            }
        )
        assert (await wire.idle())["stopReason"] == "end_turn"
        assert not (tmp_path / "out.txt").exists()
        assert any(u.get("status") == "failed" for u in wire.updates)
        await wire.prompt(thread, "make a plan")
        assert (await wire.idle())["stopReason"] == "end_turn"
        plan = next(u["plan"] for u in wire.updates if u["sessionUpdate"] == "plan_update")
        assert plan["entries"] == [
            {"content": "Build", "priority": "medium", "status": "in_progress"}
        ]


@pytest.mark.integration
async def test_busy_cancel_errors_and_unknown_sessions(tmp_path, agent):
    async with agent(tmp_path) as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        await wire.prompt(thread, "wait here")
        key = await wire.send(
            "session/prompt", sessionId=thread, prompt=[{"type": "text", "text": "overlap"}]
        )
        busy = (await wire.response(key))["error"]
        assert busy["code"] == -32600
        assert busy["message"].startswith("Agent is already processing")
        await wire.send("session/cancel", sessionId=thread)
        assert (await wire.idle())["stopReason"] == "cancelled"
        await wire.prompt(thread, "fail now")
        idle = await wire.idle()
        assert idle["stopReason"] == "error"
        assert idle["error"]["code"] == -32603
        assert "deliberate failure" in idle["error"]["message"]
        await wire.prompt(thread, "write something")
        pending = await wire.until("session/request_permission")
        await wire.send("session/cancel", sessionId=thread)
        assert (await wire.idle())["stopReason"] == "cancelled"
        assert not (tmp_path / "out.txt").exists()
        await wire.prompt(thread, "try again")
        assert (await wire.idle())["stopReason"] == "end_turn"
        assert wire.cancelled == [pending["id"]]
        key = await wire.send("session/resume", cwd=str(tmp_path), sessionId="missing")
        error = (await wire.response(key))["error"]
        assert error["code"] == -32002
        assert error["data"] == {"sessionId": "missing"}


@pytest.mark.integration
async def test_v1_blocking_prompt_and_load(tmp_path, agent):
    async with agent(tmp_path, 1) as wire:
        params = {"cwd": str(tmp_path), "mcpServers": []}
        created = await wire.rpc("session/new", **params)
        thread = created["sessionId"]
        assert created["configOptions"][0]["id"] == "model"
        result = await wire.prompt(thread, "hi")
        assert result["stopReason"] == "end_turn"
        assert not any(u["sessionUpdate"] == "state_update" for u in wire.updates)
        await wire.rpc("session/close", sessionId=thread)
        wire.updates.clear()
        await wire.rpc("session/load", sessionId=thread, **params)
        assert wire.updates[0]["sessionUpdate"] == "user_message_chunk"
        assert wire.updates[1]["content"]["text"] == "a answer"


@pytest.mark.integration
async def test_v1_tool_approval_and_cancellation(tmp_path, agent):
    async with agent(tmp_path, 1) as wire:
        params = {"cwd": str(tmp_path), "mcpServers": []}
        thread = (await wire.rpc("session/new", **params))["sessionId"]
        await wire.rpc(
            "session/set_config_option", configId="model", value="sample:b", sessionId=thread
        )
        turn = await wire.send(
            "session/prompt", sessionId=thread, prompt=[{"type": "text", "text": "write something"}]
        )
        request = await wire.until("session/request_permission")
        assert request["params"]["toolCall"]["kind"] == "edit"
        await wire.write(
            {
                "id": request["id"],
                "result": {"outcome": {"outcome": "selected", "optionId": "allow"}},
            }
        )
        assert (await wire.response(turn))["result"]["stopReason"] == "end_turn"
        assert (tmp_path / "out.txt").read_text() == "sample"
        assert any(u["sessionUpdate"] == "tool_call" for u in wire.updates)
        result = await wire.prompt(thread, "make a plan")
        assert result["stopReason"] == "end_turn"
        assert any(u["sessionUpdate"] == "plan" for u in wire.updates)
        await wire.rpc("session/close", sessionId=thread)
        await wire.rpc("session/resume", sessionId=thread, **params)
        turn = await wire.send(
            "session/prompt", sessionId=thread, prompt=[{"type": "text", "text": "wait here"}]
        )
        await wire.rpc("session/list", cwd=str(tmp_path))
        await wire.send("session/cancel", sessionId=thread)
        assert (await wire.response(turn))["result"]["stopReason"] == "cancelled"


@pytest.mark.integration
async def test_session_isolation_and_compact(tmp_path, agent):
    other = tmp_path / "other"
    other.mkdir()
    async with agent(tmp_path) as wire:
        first = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        second = (await wire.rpc("session/new", cwd=str(other)))["sessionId"]
        await wire.rpc(
            "session/set_config_option",
            sessionId=first,
            configId="model",
            type="id",
            value="sample:b",
        )
        await wire.prompt(first, "wait here")
        await wire.prompt(second, "test second")
        assert (await wire.idle())["stopReason"] == "end_turn"
        assert any(u.get("content") == {"text": "a ", "type": "text"} for u in wire.updates)
        await wire.rpc("session/close", sessionId=first)
        assert wire.updates[-1]["stopReason"] == "cancelled"
        key = await wire.send("session/resume", sessionId=first, cwd=str(other))
        assert (await wire.response(key))["error"]["code"] == -32002
        await wire.prompt(second, "/compact")
        assert (await wire.idle())["stopReason"] == "end_turn"
        assert [u["status"] for u in wire.updates if "compactionId" in u] == [
            "in_progress",
            "completed",
        ]


@pytest.mark.integration
async def test_auth_required_only_when_opening_a_runtime(tmp_path, agent, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "signed-out"))
    async with agent(tmp_path, model="openai-codex:gpt-6.3-astra") as wire:
        assert (await wire.rpc("session/list", cwd=str(tmp_path)))["sessions"] == []
        assert not (tmp_path / ".py").exists()
        key = await wire.send("session/new", cwd=str(tmp_path))
        error = (await wire.response(key))["error"]
        assert error["code"] == -32000
        assert "codex login" in error["message"]
        assert "signed-out" not in str(error)


@pytest.mark.integration
async def test_v1_elicitation(tmp_path, agent):
    async with agent(tmp_path, 1) as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path), mcpServers=[]))["sessionId"]
        turn = await wire.send(
            "session/prompt", sessionId=thread, prompt=[{"type": "text", "text": "ask me"}]
        )
        form = await wire.until("elicitation/create")
        await wire.write(
            {"id": form["id"], "result": {"action": "accept", "content": {"Color": "Red"}}}
        )
        assert (await wire.response(turn))["result"]["stopReason"] == "end_turn"
        assert any("Red" in u.get("rawOutput", "") for u in wire.updates)
