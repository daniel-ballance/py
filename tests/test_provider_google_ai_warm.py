"""A Google AI model warms one `agy acp` process ahead of the first prompt, then reuses it."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from acp import schema as acp_schema
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from py_agent.bootstrap import acp as acp_command
from py_agent.bootstrap.cli import build_parser, build_settings_from_args
from py_agent.providers.google_ai import launch
from py_agent.providers.google_ai.events import IDLE_HOST, AntigravityACPClient, TextChunkEvent
from py_agent.providers.google_ai.model import GoogleAIModel
from py_agent.providers.google_ai.provider import GoogleAIProvider

_TOOLS = ModelRequestParameters(function_tools=[ToolDefinition(name="shell", description="run")])
_ASK = ModelRequest(parts=[UserPromptPart(content="hello")], conversation_id="conv-warm")


@dataclass
class _Agy:
    """Record every process `agy acp` would have been and every session opened on one."""

    first_session: asyncio.Event = field(default_factory=asyncio.Event)
    spawned: list[str] = field(default_factory=list)
    stopped: list[str] = field(default_factory=list)
    sessions: list[SimpleNamespace] = field(default_factory=list)
    verdicts: list[str] = field(default_factory=list)
    holding: asyncio.Event = field(default_factory=asyncio.Event)
    exited: bool = False
    broken: bool = False
    hold: bool = False
    chatty: bool = False

    @asynccontextmanager
    async def spawn(
        self, client: AntigravityACPClient, *_args: object, cwd: str, **_kwargs: object
    ) -> AsyncGenerator[tuple[_Conn, SimpleNamespace]]:
        self.spawned.append(cwd)
        try:
            yield _Conn(self, client), SimpleNamespace(returncode=0 if self.exited else None)
        finally:
            self.stopped.append(cwd)


@dataclass
class _Conn:
    agy: _Agy
    client: AntigravityACPClient

    async def initialize(self, **kwargs: object) -> object:
        return kwargs

    async def new_session(
        self, *, cwd: str, mcp_servers: list[object], system_prompt: object
    ) -> object:
        if self.agy.broken:
            msg = "agy refused the session"
            raise RuntimeError(msg)
        if self.agy.hold:
            self.agy.holding.set()
            await asyncio.Event().wait()
        if self.agy.chatty and not mcp_servers:
            await self._speak_unprompted()
        opened = SimpleNamespace(cwd=cwd, servers=len(mcp_servers), prompt=system_prompt)
        self.agy.sessions.append(opened)
        self.agy.first_session.set()
        return SimpleNamespace(session_id=f"s{len(self.agy.sessions)}", config_options=[])

    async def _speak_unprompted(self) -> None:
        await self.client.session_update("s0", _chunk("nobody asked"))
        call = acp_schema.ToolCallUpdate(tool_call_id="c0", title="shell", raw_input={})
        allow = acp_schema.PermissionOption(option_id="yes", name="Allow", kind="allow_once")
        answer = await self.client.request_permission("s0", call, [allow])
        self.agy.verdicts.append(answer.outcome.outcome)

    async def set_config_option(self, **kwargs: object) -> object:
        return kwargs

    async def prompt(self, *, session_id: str, prompt: list[object]) -> object:
        _ = prompt
        await self.client.session_update(session_id, _chunk("warm-done"))
        return SimpleNamespace(stop_reason="end_turn", usage=None)

    async def cancel(self, *, session_id: str) -> object:
        return session_id


def _chunk(text: str) -> acp_schema.AgentMessageChunk:
    return acp_schema.AgentMessageChunk(
        session_update="agent_message_chunk",
        content=acp_schema.TextContentBlock(type="text", text=text),
    )


def _warm_up() -> asyncio.Task[launch.WarmStart | None]:
    [task] = launch._warming.values()
    return task


def _is_dir(path: str) -> bool:
    return Path(path).is_dir()


@pytest.fixture
def agy(monkeypatch: pytest.MonkeyPatch) -> _Agy:
    fake = _Agy()
    monkeypatch.setattr(launch, "spawn_acp_agent_process", fake.spawn)
    return fake


@pytest.fixture
def binary(tmp_path: Path) -> Path:
    path = tmp_path / "agy"
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    return path


@pytest.fixture
def model(binary: Path) -> GoogleAIModel:
    return GoogleAIModel("gemini-4-neon", provider=GoogleAIProvider(cli_path=binary))


async def test_first_request_reuses_the_warm_process_and_its_sandbox(
    agy: _Agy, model: GoogleAIModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PY_OFFLINE_MODELS")
    async with model:
        await agy.first_session.wait()
        response = await model.request([_ASK], None, _TOOLS)
        assert response.text == "warm-done"
        assert len(agy.spawned) == 1, "the first request must not start a second process"
        warm_up, real = agy.sessions
        assert (warm_up.servers, warm_up.prompt) == (0, None)
        assert real.servers == 1
        assert real.prompt is not None
        assert real.cwd == warm_up.cwd == agy.spawned[0]
        assert _is_dir(real.cwd)
    assert agy.stopped == agy.spawned
    assert not _is_dir(real.cwd)
    assert not launch._warming


async def test_unclaimed_or_dead_warm_processes_never_reach_a_request(
    agy: _Agy, model: GoogleAIModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PY_OFFLINE_MODELS")
    async with model:
        await agy.first_session.wait()
    assert agy.stopped == agy.spawned
    assert len(agy.spawned) == 1
    assert not launch._warming

    agy.exited = True
    async with model:
        response = await model.request([_ASK], None, _TOOLS)
        assert response.text == "warm-done"
        assert len(agy.spawned) == 3, "a warm process that exited is replaced by a fresh one"
    assert sorted(agy.stopped) == sorted(agy.spawned)


async def test_offline_mode_and_a_missing_binary_start_nothing(
    agy: _Agy, model: GoogleAIModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with model:
        await asyncio.sleep(0)
        assert not agy.spawned
        assert (await model.request([_ASK], None, _TOOLS)).text == "warm-done"
        assert len(agy.spawned) == 1, "with nothing warm the request starts its own process"
    monkeypatch.delenv("PY_OFFLINE_MODELS")
    missing = GoogleAIProvider(cli_path=tmp_path / "absent")
    async with GoogleAIModel("gemini-4-neon", provider=missing):
        await asyncio.sleep(0)
    assert len(agy.spawned) == 1
    assert not launch._warming


async def test_a_failed_warm_start_leaves_the_fault_to_the_first_request(
    agy: _Agy, model: GoogleAIModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PY_OFFLINE_MODELS")
    agy.broken = True
    async with model:
        assert await _warm_up() is None
        with pytest.raises(UserError, match="Failed to start Antigravity ACP"):
            await model.request([_ASK], None, _TOOLS)
        assert len(agy.spawned) == 2, "the request makes its own attempt and reports it"
    assert sorted(agy.stopped) == sorted(agy.spawned)


async def test_a_warm_process_that_speaks_before_it_is_claimed_is_ignored_and_denied(
    agy: _Agy, model: GoogleAIModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PY_OFFLINE_MODELS")
    agy.chatty = True
    async with model:
        response = await model.request([_ASK], None, _TOOLS)
        assert response.text == "warm-done"
    assert agy.verdicts == ["cancelled"]
    assert IDLE_HOST.registered_tool_properties == {}
    IDLE_HOST.expect_bridged_call("c0", "shell", {})
    await IDLE_HOST.enqueue(TextChunkEvent(text="dropped"))


async def test_a_request_cancelled_while_waiting_stops_the_warm_start(
    agy: _Agy, model: GoogleAIModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PY_OFFLINE_MODELS")
    agy.hold = True
    claimed = asyncio.Event()
    take = launch._take

    def claim(provider: GoogleAIProvider) -> asyncio.Task[launch.WarmStart | None] | None:
        claimed.set()
        return take(provider)

    monkeypatch.setattr(launch, "_take", claim)
    async with model:
        warm_up = _warm_up()
        request = asyncio.create_task(model.request([_ASK], None, _TOOLS))
        await agy.holding.wait()
        await claimed.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        with pytest.raises(asyncio.CancelledError):
            await warm_up
    assert agy.stopped == agy.spawned
    assert not agy.sessions


async def test_acp_warms_the_configured_backend_and_stops_it_on_exit(
    agy: _Agy, binary: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PY_OFFLINE_MODELS")
    monkeypatch.setenv("PY_GOOGLE_AI_CLI_PATH", str(binary))
    args = build_parser().parse_args(["--acp", "--model", "google-ai:gemini-4-neon"])
    warmed = []

    async def serve(host: acp_command.AcpHost, **_options: object) -> None:
        assert host.prewarmed
        warmed.append(await _warm_up())

    monkeypatch.setattr(acp_command, "serve", serve)
    await acp_command._serve(acp_command.AcpHost(args, build_settings_from_args), "test")
    assert len(agy.spawned) == 1
    assert warmed[0] is not None
    assert agy.stopped == agy.spawned
    assert not launch._warming
