"""Tests for the Google AI Ultra ACP provider (Antigravity + FastMCP bridge)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from acp import schema as acp_schema
from pydantic_ai.exceptions import ModelAPIError, UserError
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from py_agent._shims.antigravity_cli.bridge import (
    match_bridged_tool_name,
    strip_synthetic_tool_summary,
)
from py_agent.config import PySettings
from py_agent.providers.google_ai import auth as google_auth
from py_agent.providers.google_ai.acp_config import (
    ACPThinkingOption,
    acp_command_args,
    build_acp_mcp_server,
    build_acp_prompt_blocks,
    build_acp_system_prompt,
    extract_model_options,
    extract_thinking_option,
    format_acp_instructions,
    resolve_acp_thinking_value,
    wrap_turn_instructions,
)
from py_agent.providers.google_ai.auth import (
    has_antigravity_credentials,
    resolve_antigravity_binary,
)
from py_agent.providers.google_ai.auth import subprocess_env as google_subprocess_env
from py_agent.providers.google_ai.events import (
    AntigravityACPClient,
    NativeToolCallEvent,
    NativeToolReturnEvent,
    TextChunkEvent,
    ThoughtChunkEvent,
    ToolCallEvent,
    UsageEvent,
    usage_from_acp,
)
from py_agent.providers.google_ai.events import StepBoundary as ACPStepBoundary
from py_agent.providers.google_ai.events import StreamCancelled as ACPStreamCancelled
from py_agent.providers.google_ai.events import map_stop_reason as acp_map_stop_reason
from py_agent.providers.google_ai.model import GoogleAIModel
from py_agent.providers.google_ai.provider import GoogleAIProvider
from py_agent.providers.google_ai.session import AntigravityACPSession

if TYPE_CHECKING:
    from pathlib import Path


def test_google_ai_auth_and_acp_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\n", encoding="utf-8")
    resolved = resolve_antigravity_binary(cli_path=fake_agy)
    assert resolved.path == fake_agy
    assert resolved.source == "configured"

    with pytest.raises(UserError, match="does not exist"):
        resolve_antigravity_binary(cli_path=tmp_path / "missing-agy")

    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "goog-key")
    env = google_subprocess_env()
    assert "GEMINI_API_KEY" not in env
    assert "GOOGLE_API_KEY" not in env

    monkeypatch.setenv("HOME", str(tmp_path))
    assert has_antigravity_credentials(cli_path=fake_agy) is False
    auth_dir = tmp_path / ".gemini" / "antigravity-cli"
    auth_dir.mkdir(parents=True)
    (auth_dir / "oauth").write_text("tok", encoding="utf-8")
    assert has_antigravity_credentials(cli_path=fake_agy) is True

    assert "--disable-telemetry" in acp_command_args(disable_telemetry=True)
    assert "--disable-telemetry" not in acp_command_args(disable_telemetry=False)

    fake_options = [
        SimpleNamespace(
            id="model",
            options=[
                SimpleNamespace(value="gemini-4-neon"),
                SimpleNamespace(value="gemini-2.5-pro"),
            ],
        ),
        SimpleNamespace(
            id="thinking",
            type="select",
            options=[
                SimpleNamespace(
                    options=[SimpleNamespace(value="off"), SimpleNamespace(value="low")]
                ),
                SimpleNamespace(value="high"),
            ],
        ),
    ]
    assert extract_model_options(fake_options) == ("model", ["gemini-4-neon", "gemini-2.5-pro"])
    t_opt = extract_thinking_option(fake_options)
    assert t_opt == ACPThinkingOption(
        config_id="thinking", is_boolean=False, allowed_values=("off", "low", "high")
    )
    off_flag = False
    on_flag = True
    assert resolve_acp_thinking_value(off_flag, t_opt) == "off"
    assert resolve_acp_thinking_value("medium", t_opt) == "high"
    assert (
        resolve_acp_thinking_value(on_flag, ACPThinkingOption(config_id="t", is_boolean=True))
        is True
    )

    instr = format_acp_instructions("Base", server_name="py", registered_tools={"run_code"})
    assert "mcp_py_run_code" in instr
    assert "<py_instructions>" in wrap_turn_instructions(instr, "hello")
    assert (
        build_acp_mcp_server(server_name="py", url="http://127.0.0.1:1/mcp", headers={"X": "1"})
        is not None
    )
    assert build_acp_system_prompt("") is None
    assert build_acp_system_prompt("hello") is not None

    blocks = build_acp_prompt_blocks(
        "hello",
        [
            BinaryContent(data=b"i", media_type="image/png"),
            BinaryContent(data=b"a", media_type="audio/wav"),
            BinaryContent(data=b"p", media_type="application/pdf"),
        ],
    )
    assert len(blocks) == 4
    assert len(build_acp_prompt_blocks("", [])) == 1

    assert (
        match_bridged_tool_name("mcp_py_shell", server_name="py", registered={"shell"}) == "shell"
    )
    assert match_bridged_tool_name("host_bash", server_name="py", registered={"shell"}) is None
    assert strip_synthetic_tool_summary({"a": 1, "toolSummary": "x"}, {"a"}) == {"a": 1}
    assert strip_synthetic_tool_summary({"a": 1, "toolSummary": "x"}, {"a", "toolSummary"}) == {
        "a": 1,
        "toolSummary": "x",
    }


def test_resolve_antigravity_binary_follows_dynamic_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(
        google_auth,
        "_SYSTEM_AGY_PATHS",
        (google_auth._SYSTEM_AGY_PATHS[0], tmp_path / "missing" / "agy"),
    )
    home1 = tmp_path / "home1"
    home1.mkdir()
    monkeypatch.setenv("HOME", str(home1))
    with pytest.raises(UserError, match="not found on PATH"):
        resolve_antigravity_binary()
    assert has_antigravity_credentials() is False

    agy1 = home1 / ".local" / "bin" / "agy"
    agy1.parent.mkdir(parents=True)
    agy1.write_text("#!/bin/sh\n", encoding="utf-8")
    info1 = resolve_antigravity_binary()
    assert info1.path == agy1
    assert info1.source == "system"

    home2 = tmp_path / "home2"
    agy2 = home2 / ".local" / "bin" / "agy"
    agy2.parent.mkdir(parents=True)
    agy2.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home2))
    info2 = resolve_antigravity_binary()
    assert info2.path == agy2
    assert info2.source == "system"


async def _check_permissions(client: AntigravityACPClient, server: str, *, envelope: bool):
    perm_options = [
        acp_schema.PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
        acp_schema.PermissionOption(option_id="deny", name="Deny", kind="reject_once"),
    ]
    args = {"cmd": "pwd", "toolSummary": "synthetic"}
    payload = {"ServerName": server, "ToolName": "shell", "Arguments": args}
    title = "call_mcp_tool" if envelope else "mcp_py_shell"
    raw = payload if envelope else args
    for invalid in (
        {**payload, "ServerName": "other"},
        {**payload, "ToolName": "unregistered"},
        {**payload, "Arguments": "pwd"},
        None,
    ):
        denied = await client.request_permission(
            "acp-1",
            acp_schema.ToolCallUpdate(tool_call_id="bad", title="call_mcp_tool", raw_input=invalid),
            perm_options,
        )
        assert denied.outcome.outcome == "cancelled"
    permitted = acp_schema.ToolCallUpdate(tool_call_id="c1", title=title, raw_input=raw)
    stale = await client.request_permission("stale", permitted, perm_options)
    assert stale.outcome.outcome == "cancelled"
    denied_only = await client.request_permission("acp-1", permitted, perm_options[1:])
    assert denied_only.outcome.outcome == "cancelled"
    allowed_mcp = await client.request_permission(
        "acp-1",
        permitted,
        perm_options,
    )
    assert getattr(allowed_mcp.outcome, "option_id", None) == "allow"

    denied_host = await client.request_permission(
        "acp-1",
        acp_schema.ToolCallUpdate(tool_call_id="c2", title="run_shell_command"),
        perm_options,
    )
    assert getattr(denied_host.outcome, "outcome", None) == "cancelled"

    allowed_search = await client.request_permission(
        "acp-1",
        acp_schema.ToolCallUpdate(tool_call_id="c3", title="search_web", kind="search"),
        perm_options,
    )
    assert getattr(allowed_search.outcome, "option_id", None) == "allow"

    return title, raw


@pytest.mark.asyncio
@pytest.mark.parametrize("envelope", [False, True])
async def test_google_ai_acp_client_and_permissions(tmp_path: Path, *, envelope: bool) -> None:
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\n", encoding="utf-8")
    provider = GoogleAIProvider(
        cli_path=fake_agy, settings=PySettings(google_ai_disable_telemetry=True)
    )
    assert provider.name == "google-ai"
    assert provider.canonical_system == "google"
    assert provider.model_profile("gemini-4-neon") is not None

    model = GoogleAIModel("gemini-4-neon", provider=provider)
    session = model._acp_session
    assert isinstance(session, AntigravityACPSession)
    assert WebSearchTool in GoogleAIModel.supported_native_tools()

    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name="shell",
                description="run",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                },
            )
        ],
        native_tools=[WebSearchTool()],
    )
    session._set_request_tools(params)
    assert "shell" in session.registered_tool_names
    assert session.allow_native_web_search is True

    client = AntigravityACPClient(session=session)
    session._client = client
    session._acp_session_id = "acp-1"
    session._turn_in_progress = True
    session._get_bridge().turns.begin_turn()

    title, raw = await _check_permissions(client, session.server_name, envelope=envelope)

    await client.session_update(
        "acp-1",
        acp_schema.AgentThoughtChunk(
            session_update="agent_thought_chunk",
            content=acp_schema.TextContentBlock(type="text", text="thinking"),
        ),
    )
    await client.session_update(
        "acp-1",
        acp_schema.AgentMessageChunk(
            session_update="agent_message_chunk",
            content=acp_schema.TextContentBlock(type="text", text="hello"),
        ),
    )
    await client.session_update(
        "acp-1",
        acp_schema.ToolCallStart(
            session_update="tool_call",
            tool_call_id="ws-1",
            title="search_web",
            kind="search",
            raw_input={"query": "python"},
        ),
    )
    await client.session_update(
        "acp-1",
        acp_schema.ToolCallProgress(
            session_update="tool_call_update",
            tool_call_id="ws-1",
            status="completed",
            raw_output={"results": ["ok"]},
        ),
    )
    await client.session_update(
        "acp-1",
        acp_schema.ToolCallStart(
            session_update="tool_call",
            tool_call_id="mcp-1",
            title=title,
            raw_input=raw,
        ),
    )
    assert acp_map_stop_reason("max_tokens") == "length"
    acp_usage = usage_from_acp(
        SimpleNamespace(input_tokens=10, output_tokens=20, cached_read_tokens=5, thought_tokens=3)
    )
    assert acp_usage.input_tokens == 10
    assert acp_usage.output_reasoning_tokens == 3

    streamed = model._build_streamed_response(ModelRequestParameters())
    async for _ in streamed:
        pass
    msg = streamed.get()
    assert any(isinstance(p, ThinkingPart) for p in msg.parts)
    assert any(isinstance(p, TextPart) and p.content == "hello" for p in msg.parts)
    assert any(isinstance(p, NativeToolCallPart) for p in msg.parts)
    assert any(isinstance(p, NativeToolReturnPart) for p in msg.parts)
    assert any(
        isinstance(p, ToolCallPart)
        and p.tool_name == "shell"
        and p.args_as_dict() == {"cmd": "pwd"}
        for p in msg.parts
    )


@pytest.mark.asyncio
async def test_google_ai_model_stream_events_and_cancel(tmp_path: Path) -> None:
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\n", encoding="utf-8")
    provider = GoogleAIProvider(
        cli_path=fake_agy, settings=PySettings(google_ai_disable_telemetry=True)
    )
    model = GoogleAIModel("gemini-4-neon", provider=provider)
    session = model._acp_session
    acp_usage = usage_from_acp(
        SimpleNamespace(input_tokens=10, output_tokens=20, cached_read_tokens=5, thought_tokens=3)
    )
    await session.enqueue(UsageEvent(usage=acp_usage))
    await session.enqueue(ACPStepBoundary(turn_complete=True, finish_reason="error", error="fail"))
    err_stream = model._build_streamed_response(ModelRequestParameters())
    with pytest.raises(ModelAPIError):
        async for _ in err_stream:
            pass

    await session.enqueue(ThoughtChunkEvent(text="t"))
    await session.enqueue(TextChunkEvent(text="x"))
    await session.enqueue(NativeToolCallEvent(tool_call_id="1", tool_name="web_search", args={}))
    await session.enqueue(
        NativeToolReturnEvent(tool_call_id="1", tool_name="web_search", content="ok", failed=False)
    )
    await session.enqueue(ToolCallEvent(tool_call_id="2", tool_name="shell", args={"cmd": "ls"}))
    await session.enqueue(ACPStepBoundary(turn_complete=True, finish_reason="stop"))
    ok_stream = model._build_streamed_response(ModelRequestParameters())
    async for _ in ok_stream:
        pass
    assert getattr(ok_stream, "step_complete", False) is True

    prompt_txt = session._compose_prompt_text(
        [ModelRequest(parts=[UserPromptPart(content="hi")])], newly_started=True
    )
    assert "hi" in prompt_txt

    await session.cancel_stream()
    assert isinstance(await session.next_event(), ACPStreamCancelled)
    await session.reset()


@pytest.mark.asyncio
async def test_google_ai_session_full_turn_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\n", encoding="utf-8")
    applied_configs: list[tuple[str, object]] = []

    class _FakeACPConn:
        def __init__(self, client: AntigravityACPClient) -> None:
            self._client = client

        async def initialize(self, **kwargs: object) -> object:
            return kwargs

        async def new_session(
            self,
            *,
            cwd: str,
            mcp_servers: list[object],
            system_prompt: object,
        ) -> object:
            _ = (cwd, mcp_servers, system_prompt)
            return SimpleNamespace(
                session_id="acp-live-1",
                config_options=[
                    SimpleNamespace(id="model", options=[SimpleNamespace(value="gemini-4-neon")]),
                    SimpleNamespace(
                        id="thinking",
                        type="select",
                        options=[SimpleNamespace(value="low"), SimpleNamespace(value="high")],
                    ),
                ],
            )

        async def set_config_option(
            self, *, config_id: str, session_id: str, value: str | bool
        ) -> object:
            _ = session_id
            applied_configs.append((config_id, value))
            return None

        async def prompt(self, *, session_id: str, prompt: list[object]) -> object:
            _ = prompt
            await self._client.session_update(
                session_id,
                acp_schema.AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=acp_schema.TextContentBlock(type="text", text="acp-done"),
                ),
            )
            return SimpleNamespace(
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=3, output_tokens=2),
            )

        async def cancel(self, *, session_id: str) -> object:
            _ = session_id
            return None

    @asynccontextmanager
    async def _fake_spawn(client: AntigravityACPClient, *_args: object, **_kwargs: object):
        yield _FakeACPConn(client), None

    monkeypatch.setattr("py_agent.providers.google_ai.launch.spawn_acp_agent_process", _fake_spawn)
    provider = GoogleAIProvider(cli_path=fake_agy)
    model = GoogleAIModel("gemini-4-neon", provider=provider)
    req = ModelRequest(parts=[UserPromptPart(content="hello")], conversation_id="conv-g1")
    response = await model.request([req], ModelSettings(thinking="high"), ModelRequestParameters())
    assert response.text == "acp-done"
    assert ("model", "gemini-4-neon") in applied_configs
    assert ("thinking", "high") in applied_configs
    await model.__aexit__()
