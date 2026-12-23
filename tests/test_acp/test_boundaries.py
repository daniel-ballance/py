"""Check installation, workspace boundaries and session errors on the ACP wire."""

import asyncio
import json
import socket

import pytest
from acp import RequestError
from pydantic_ai.exceptions import UserError

from py_agent.bootstrap import acp as bootstrap
from py_agent.bootstrap.cli import build_parser, build_settings_from_args, main
from py_agent.interfaces import acp
from py_agent.interfaces.acp.config import Controls
from py_agent.plugins import PluginRegistry
from py_agent.protocol import ModelCatalogEntry
from py_agent.telemetry import TelemetryUnavailableError
from py_agent.telemetry.setup import INSTALL_HINT


def test_missing_acp_extra(monkeypatch, capsys):
    monkeypatch.setattr(bootstrap, "find_spec", lambda _name: None)
    assert main(["acp"]) == 1
    output = capsys.readouterr()
    assert not output.out
    assert "--extra acp" in output.err


@pytest.mark.integration
async def test_stdio_entrypoint_enforces_workspace(tmp_path, monkeypatch):
    left, right = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=left)

    async def streams(*, limit):
        return await asyncio.open_connection(sock=right, limit=limit)

    monkeypatch.setattr(acp, "stdio_streams", streams)
    task = asyncio.create_task(asyncio.to_thread(main, ["acp", "--workspace", str(tmp_path)]))
    frames = [
        ("initialize", {"protocolVersion": 2, "info": {"name": "test", "version": "1"}}),
        ("session/list", {"cwd": str(tmp_path.parent)}),
        ("session/list", {}),
    ]
    results = []
    try:
        for i, (method, params) in enumerate(frames, 1):
            frame = {"jsonrpc": "2.0", "id": i, "method": method, "params": params}
            writer.write(json.dumps(frame).encode() + b"\n")
            await writer.drain()
            results.append(json.loads(await asyncio.wait_for(reader.readline(), 5)))
    finally:
        writer.close()
        await writer.wait_closed()
        assert await asyncio.wait_for(task, 5) == 0
    assert results[0]["result"]["protocolVersion"] == 2
    assert results[1]["error"]["code"] == -32602
    assert results[2]["result"]["sessions"] == []


@pytest.mark.parametrize(
    ("reason", "code"), [("Missing API key", -32000), ("Invalid model", -32602)]
)
def test_model_setup_errors_are_sanitized(tmp_path, monkeypatch, reason, code):
    def unavailable(*args, **kwargs):
        raise UserError(reason + " (private details)")

    monkeypatch.setattr(bootstrap, "LocalRuntime", unavailable)
    args = build_parser().parse_args(["--acp"])
    host = bootstrap.AcpHost(args, build_settings_from_args)
    with pytest.raises(RequestError) as exc:
        host.runtime(tmp_path, {})
    assert exc.value.code == code
    assert "private details" not in str(exc.value)


def test_telemetry_without_its_extra_names_the_extra(tmp_path, monkeypatch):
    def missing(_settings):
        raise TelemetryUnavailableError(INSTALL_HINT)

    monkeypatch.setattr(bootstrap, "configure_telemetry", missing)
    host = bootstrap.AcpHost(build_parser().parse_args(["--acp"]), build_settings_from_args)
    with pytest.raises(RequestError) as exc:
        host.runtime(tmp_path, {})
    assert exc.value.code == -32602
    assert "telemetry extra" in str(exc.value)


async def test_mcp_name_conflict(tmp_path, agent):
    async with agent(tmp_path) as wire:
        config = tmp_path / "py-home/config.toml"
        with config.open("a") as settings:
            settings.write('[mcp_servers.docs]\ncommand="existing"\n')
        key = await wire.send(
            "session/new",
            cwd=str(tmp_path),
            mcpServers=[{"name": "docs", "type": "stdio", "command": "replacement"}],
        )
        error = (await wire.response(key))["error"]
        assert error["code"] == -32602
        assert "conflicts" in error["message"]


@pytest.mark.parametrize("version", [1, 2])
async def test_session_params_rejected_before_open(tmp_path, agent, version):
    async with agent(tmp_path, version) as wire:
        for method, args in (
            ("session/list", {"cursor": "bad"}),
            ("session/list", {"cwd": "relative"}),
            (
                "session/new",
                {
                    "cwd": str(tmp_path),
                    "mcpServers": [],
                    "additionalDirectories": [str(tmp_path.parent)],
                },
            ),
        ):
            key = await wire.send(method, **args)
            assert (await wire.response(key))["error"]["code"] == -32602
        assert not (tmp_path / ".py").exists()


async def test_duplicate_session_unsupported_replay_and_missing_id(tmp_path, agent, monkeypatch):
    monkeypatch.chdir(tmp_path)
    async with agent(tmp_path) as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        request = {"sessionId": thread, "cwd": str(tmp_path)}
        duplicate = await wire.send("session/resume", **request)
        assert (await wire.response(duplicate))["error"]["code"] == -32600
        await wire.rpc("session/close", sessionId=thread)
        replay = await wire.send("session/resume", replayFrom={"type": "unknown"}, **request)
        assert (await wire.response(replay))["error"]["code"] == -32602
        for method in ("session/close", "session/delete"):
            key = await wire.send(method, sessionId="missing")
            assert (await wire.response(key))["error"]["code"] == -32002


async def test_model_discovery_failure_keeps_configured_model(tmp_path):
    async def offline():
        raise TimeoutError

    args = build_parser().parse_args(["--acp", "--model", "test"])
    host = bootstrap.AcpHost(args, build_settings_from_args)
    async with host.runtime(tmp_path, {}) as runtime:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runtime.catalog, "list_models", offline)
            controls = await Controls.discover(runtime, "id")
        assert controls.options()[0].current_value == "test"
        assert list(controls.models) == ["test"]


def test_acp_only_flags_require_acp_and_a_matching_model(capsys):
    assert main(["--provider", "claude"]) == 2
    assert main(["--plugins", "--without-plugin", "git"]) == 2
    assert main(["acp", "--provider", "claude", "--model", "x:grok-4.6"]) == 2
    errors = capsys.readouterr().err
    assert "--provider requires acp." in errors
    assert "--without-plugin requires acp." in errors
    assert "--model must belong to --provider." in errors


def test_provider_scope_picks_default_model_and_disables_other_providers(monkeypatch):
    monkeypatch.setenv(
        "PY_SCOPED_MODELS", '["openai-codex:gpt-6.3-astra", "claude:claude-fable-5-2"]'
    )
    settings = build_settings_from_args(build_parser().parse_args(["--acp"]))
    claude = bootstrap.scope_to_provider(settings, "claude")
    assert claude.model == "claude:claude-fable-5-2"
    assert {"chatgpt", "google-ai", "x"} <= set(claude.disabled_plugins)
    assert "claude" not in claude.disabled_plugins
    assert bootstrap.scope_to_provider(settings, "chatgpt").model == settings.model
    assert bootstrap.scope_to_provider(settings, "x").model.startswith("x:")
    monkeypatch.setenv("PY_SCOPED_MODELS", "[]")
    unscoped = build_settings_from_args(build_parser().parse_args(["--acp"]))
    assert bootstrap.scope_to_provider(unscoped, "claude").model == "claude:claude-opus-5-6"


async def test_provider_flag_offers_only_that_providers_models(tmp_path):
    rows = [
        ModelCatalogEntry(
            spec=spec, provider=spec.partition(":")[0], model_id=spec.partition(":")[2]
        )
        for spec in (
            "openai-codex:gpt-6.3-astra",
            "claude:claude-opus-5-5",
            "google-ai:claude-opus-5-5",
            "sample:a",
        )
    ]

    async def catalog():
        return rows

    args = build_parser().parse_args(["--acp", "--provider", "claude"])
    host = bootstrap.AcpHost(args, build_settings_from_args)
    async with host.runtime(tmp_path, {}) as runtime:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runtime.catalog, "list_models", catalog)
            controls = await Controls.discover(runtime, "id", "claude")
        model = controls.options()[0]
        assert controls.model.startswith("claude:")
        names = {option.value: option.name for option in model.options}
        assert names["claude:claude-opus-5-5"] == "Claude Opus 5.5"
        assert all(spec.startswith("claude:") for spec in names)


def test_without_plugin_shapes_every_acp_session_like_the_t3_launcher(tmp_path):
    home = tmp_path / "py-home"
    home.mkdir()
    (home / "config.toml").write_text(
        'enabled_plugins = ["permissions", "plan", "subagents", "git"]\n'
        'disabled_plugins = ["git"]\n'
    )
    flags = [f"--without-plugin={name}" for name in ("subagents", "subagents", "permissions")]
    host = bootstrap.AcpHost(build_parser().parse_args(["--acp", *flags]), build_settings_from_args)
    plugins = PluginRegistry()
    settings = host._settings(tmp_path, plugins)
    assert settings.disabled_plugins == ("git", "subagents", "permissions")
    assert plugins.names == ("plan", "permissions"), "a global permissions policy stays on"


@pytest.mark.integration
async def test_skill_is_rendered_for_model(tmp_path, agent):
    async with agent(tmp_path) as wire:
        folder = tmp_path / "py-home/skills/sample-plan"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            "---\nname: sample-plan\ndescription: Example skill.\n---\n"
            "\nmake a plan for $ARGUMENTS\n"
        )
        created = await wire.rpc("session/new", cwd=str(tmp_path))
        assert any(c["name"] == "skill:sample-plan" for c in created["availableCommands"])
        await wire.prompt(created["sessionId"], "/skill:sample-plan testing")
        assert (await wire.idle())["stopReason"] == "end_turn"
        assert any(u["sessionUpdate"] == "plan_update" for u in wire.updates)


async def test_v1_turn_error_and_unadvertised_compaction(tmp_path, agent):
    async with agent(tmp_path, 1) as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path), mcpServers=[]))["sessionId"]
        turn = await wire.send(
            "session/prompt", sessionId=thread, prompt=[{"type": "text", "text": "fail now"}]
        )
        error = (await wire.response(turn))["error"]
        assert error["code"] == -32603
        assert "deliberate failure" in error["message"]
        assert (await wire.prompt(thread, "/compact"))["stopReason"] == "end_turn"
        assert not any("compactionId" in u for u in wire.updates)


async def test_acp_compact_distinguishes_not_smaller_from_noop(tmp_path, agent, monkeypatch):
    monkeypatch.setenv("PY_MODEL_OVERRIDES", '{"sample:a": {"context_window": 100}}')
    async with agent(tmp_path, trust="always") as wire:
        thread = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]

        await wire.prompt(thread, "/compact")
        assert (await wire.idle())["stopReason"] == "end_turn"
        noop_events = [u for u in wire.updates if "compactionId" in u]
        assert [u["status"] for u in noop_events] == ["in_progress", "completed"]
        assert noop_events[0]["compactionId"] == noop_events[1]["compactionId"]
        assert noop_events[1]["summary"] == [{"type": "text", "text": "No compaction needed."}]

        for _ in range(6):
            await wire.prompt(thread, "a")
            assert (await wire.idle())["stopReason"] == "end_turn"

        await wire.prompt(thread, "/compact")
        assert (await wire.idle())["stopReason"] == "end_turn"
        skipped = [u for u in wire.updates if "compactionId" in u]
        assert [u["status"] for u in skipped] == ["in_progress", "completed"]
        assert skipped[0]["compactionId"] == skipped[1]["compactionId"]
        assert skipped[1]["summary"] == [
            {
                "type": "text",
                "text": (
                    "Compaction skipped: the replacement would not reduce estimated context. "
                    "History unchanged."
                ),
            }
        ]

        long_thread = (await wire.rpc("session/new", cwd=str(tmp_path)))["sessionId"]
        for i in range(6):
            await wire.prompt(long_thread, f"turn {i} " + ("details " * 80))
            assert (await wire.idle())["stopReason"] == "end_turn"

        await wire.prompt(long_thread, "/compact")
        assert (await wire.idle())["stopReason"] == "end_turn"
        compacted = [u for u in wire.updates if "compactionId" in u]
        assert [u["status"] for u in compacted] == ["in_progress", "completed"]
        assert compacted[0]["compactionId"] == compacted[1]["compactionId"]
        assert compacted[1]["summary"] == [
            {"type": "text", "text": "History compacted to 3 messages."}
        ]
