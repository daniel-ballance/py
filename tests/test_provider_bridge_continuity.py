"""Bridged providers keep, resume or (only as a last resort) replay their backend session.

Regression coverage for a steer that replayed a 434-message history as one 1.66M-token prompt:
a screenshot in a tool result was serialized as the repr of its bytes, and every interrupt tore the
Claude Code process down, so each steer re-sent the whole history without the prompt cache.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

import pytest
from acp import schema as acp_schema
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    ResultMessage,
    SDKSessionInfo,
    SessionMessage,
    StreamEvent,
    TextBlock,
    ToolUseBlock,
    UserMessage,
)
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import (
    BinaryImage,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from py_agent._shims.fastmcp.tools import BridgedToolOutput, create_bridged_fastmcp_tool
from py_agent.providers._common import MAX_BRIDGED_IMAGE_BYTES, serialize_tool_return
from py_agent.providers._history_seed import (
    SEED_MAX_CHARS,
    render_turn_prompt,
    serialize_history_seed,
)
from py_agent.providers.claude.continuity import RESUMED_FROM_KEY, SESSION_ID_KEY
from py_agent.providers.claude.model import ClaudeModel
from py_agent.providers.claude.provider import ClaudeProvider
from py_agent.providers.google_ai.model import GoogleAIModel
from py_agent.providers.google_ai.provider import GoogleAIProvider
from py_agent.providers.google_ai.session import ACP_SESSION_ID_KEY

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from py_agent.providers.google_ai.events import AntigravityACPClient

_PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 1_540
_TOOLS = ModelRequestParameters(function_tools=[ToolDefinition(name="shell", description="run")])


def _ask(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text)])


def test_tool_result_images_are_described_and_attached_never_dumped_as_bytes() -> None:
    part = ToolReturnPart(
        tool_name="run_code",
        content=["[shot.png | image/png | 394k]\n", BinaryImage(data=_PNG, media_type="image/png")],
        tool_call_id="c1",
    )
    payload = serialize_tool_return(part)
    assert "\\x89" not in payload.content
    assert f"[image/png attachment, {len(_PNG)} bytes]" in payload.content
    assert len(payload.content) < 200
    assert [image.data for image in payload.images] == [_PNG]

    oversized = BinaryImage(data=b"0" * (MAX_BRIDGED_IMAGE_BYTES + 1), media_type="image/png")
    assert serialize_tool_return(replace(part, content=[oversized])).images == ()
    nested = serialize_tool_return(replace(part, content={"raw": b"\x00\x01"}))
    assert nested.content == '{"raw": "[2 bytes]"}'
    assert serialize_tool_return(replace(part, content=[1, 2])).content == "[1, 2]"


def test_history_replay_is_bounded_and_keeps_the_summary_and_latest_prompt() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[CompactionPart(content="Earlier work summarized.")]),
    ]
    for number in range(120):
        messages.append(_ask(f"step {number}"))
        messages.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="run_code",
                        content=["log " * 20_000, BinaryImage(data=_PNG, media_type="image/png")],
                        tool_call_id=f"c{number}",
                    )
                ]
            )
        )
    messages.append(_ask("Slop Guard itself had changes FYI"))
    seed = serialize_history_seed(messages)
    assert len(seed) < SEED_MAX_CHARS + 20_000
    assert "\\x89" not in seed
    assert "Conversation summary: Earlier work summarized." in seed
    assert "characters omitted" in seed
    assert "earlier entries omitted to fit the context budget" in seed
    assert seed.endswith("Slop Guard itself had changes FYI")


def test_turn_prompt_carries_only_what_the_backend_has_not_seen() -> None:
    first, latest = _ask("first"), _ask("latest")
    own = ModelResponse(parts=[TextPart(content="mine")], provider_name="claude")
    other = ModelResponse(parts=[TextPart(content="from gpt")], provider_name="openai-codex")
    partial = ModelResponse(parts=[TextPart(content="half")], provider_name="claude")
    history: list[ModelMessage] = [first, own, latest]
    assert render_turn_prompt(history, since=1, provider_name="claude") == "latest"

    switched: list[ModelMessage] = [first, own, _ask("ask gpt"), other, partial, latest]
    prompt = render_turn_prompt(switched, since=1, provider_name="claude")
    assert "User: ask gpt" in prompt
    assert "Assistant: from gpt" in prompt
    assert "half" not in prompt
    assert prompt.endswith("\n\nlatest")


class _FakeClaude:
    """Scripted ClaudeSDKClient: one script entry per query, recording what Py sent."""

    made: ClassVar[list[_FakeClaude]] = []
    scripts: ClassVar[list[str]] = []
    refuse_resume: ClassVar[bool] = False

    def __init__(self, *, options: ClaudeAgentOptions) -> None:
        self.options = options
        self.queries: list[object] = []
        self.interrupts = 0
        self._interrupted = asyncio.Event()
        self._session = "sess-fork" if options.fork_session else (options.resume or "sess-1")
        self._count = 0
        _FakeClaude.made.append(self)

    async def connect(self) -> None:
        if _FakeClaude.refuse_resume and self.options.resume is not None:
            msg = "No conversation found with session ID"
            raise ClaudeSDKError(msg)

    async def disconnect(self) -> None:
        return None

    async def interrupt(self) -> None:
        self.interrupts += 1
        self._interrupted.set()

    async def query(self, prompt: object) -> None:
        self.queries.append(prompt)
        self._interrupted = asyncio.Event()

    def _uuid(self) -> str:
        self._count += 1
        return f"{self._session}-m{self._count}"

    def _result(self, *, interrupted: bool) -> ResultMessage:
        return ResultMessage(
            subtype="error_during_execution" if interrupted else "success",
            duration_ms=1,
            duration_api_ms=1,
            is_error=interrupted,
            num_turns=1,
            session_id=self._session,
            stop_reason=None if interrupted else "end_turn",
        )

    def _assistant(self, block: TextBlock | ToolUseBlock) -> AssistantMessage:
        return AssistantMessage(
            content=[block], model="claude-opus-4-7", session_id=self._session, uuid=self._uuid()
        )

    async def receive_response(self) -> AsyncIterator[object]:
        script = _FakeClaude.scripts.pop(0)
        if script == "sdk-error":
            msg = "Claude Code exited after an error result"
            raise ClaudeSDKError(msg)
        if script == "reply":
            yield self._assistant(TextBlock(text="done"))
            yield self._result(interrupted=False)
            return
        if script == "tool":
            use = ToolUseBlock(id="toolu_1", name="mcp__py__shell", input={"command": "ls"})
            yield self._assistant(use)
        else:
            yield StreamEvent(
                uuid="e1",
                session_id=self._session,
                event={
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": "1\n2\n3"},
                },
            )
        await self._interrupted.wait()
        yield UserMessage(content=[TextBlock(text="[Request interrupted by user]")])
        yield self._result(interrupted=True)


@pytest.fixture
def claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ClaudeProvider:
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    _FakeClaude.made, _FakeClaude.scripts, _FakeClaude.refuse_resume = [], [], False
    monkeypatch.setattr("py_agent.providers.claude.session.ClaudeSDKClient", _FakeClaude)
    return ClaudeProvider(cli_path=fake_bin)


def _saved_transcript(
    monkeypatch: pytest.MonkeyPatch, uuids: list[str] | None, cwd: str = "/work"
) -> None:
    def info(session_id: str) -> SDKSessionInfo | None:
        if uuids is None:
            return None
        return SDKSessionInfo(session_id=session_id, summary="", last_modified=0, cwd=cwd)

    def entries(session_id: str, directory: str | None = None) -> list[SessionMessage]:
        _ = directory
        return [
            SessionMessage(type="assistant", uuid=uuid, session_id=session_id, message={})
            for uuid in uuids or []
        ]

    monkeypatch.setattr("py_agent.providers.claude.continuity.get_session_info", info)
    monkeypatch.setattr("py_agent.providers.claude.continuity.get_session_messages", entries)


@pytest.mark.asyncio
async def test_steer_interrupts_in_place_and_keeps_the_claude_session(
    claude: ClaudeProvider,
) -> None:
    model = ClaudeModel("claude-opus-4-7", provider=claude)
    first = _ask("Count to 300.")
    _FakeClaude.scripts += ["hang", "reply"]
    async with model.request_stream([first], None, _TOOLS) as stream:
        async for _ in stream:
            await stream.cancel()
            break
    interrupted = stream.get()

    steer = _ask("Stop counting; summarize instead.")
    response = await model.request([first, interrupted, steer], None, _TOOLS)
    assert response.text == "done"
    assert len(_FakeClaude.made) == 1
    client = _FakeClaude.made[0]
    assert client.interrupts == 1
    assert client.queries == ["Count to 300.", "Stop counting; summarize instead."]
    await model.__aexit__()


@pytest.mark.asyncio
async def test_steer_while_a_tool_runs_interrupts_the_pending_call(
    claude: ClaudeProvider,
) -> None:
    model = ClaudeModel("claude-opus-4-7", provider=claude)
    first = _ask("List files.")
    _FakeClaude.scripts += ["tool", "reply"]
    called = await model.request([first], None, _TOOLS)
    assert called.tool_calls[0].tool_name == "shell"
    assert model._claude_session.prompt_pending

    steer = _ask("Never mind, just say hi.")
    response = await model.request([first, called, steer], None, _TOOLS)
    assert response.text == "done"
    assert len(_FakeClaude.made) == 1
    assert _FakeClaude.made[0].interrupts == 1
    assert _FakeClaude.made[0].queries[-1] == "Never mind, just say hi."
    await model.__aexit__()


@pytest.mark.asyncio
async def test_a_tool_added_mid_turn_restarts_claude_so_it_sees_the_schema(
    claude: ClaudeProvider,
) -> None:
    model = ClaudeModel("claude-opus-4-7", provider=claude)
    first = _ask("Load the extra tools.")
    _FakeClaude.scripts += ["tool", "reply", "reply"]
    called = await model.request([first], None, _TOOLS)
    returned = ToolReturnPart(tool_name="shell", content="loaded", tool_call_id="toolu_1")
    added = ToolDefinition(name="delegate_task", description="delegate")
    more = replace(_TOOLS, function_tools=[*_TOOLS.function_tools, added])
    history = [first, called, ModelRequest(parts=[returned])]
    history.append(await model.request(history, None, more))
    assert len(_FakeClaude.made) == 2
    assert "loaded" in str(_FakeClaude.made[1].queries[0])
    await model.request([*history, _ask("Go on.")], None, _TOOLS)
    assert len(_FakeClaude.made) == 2
    await model.__aexit__()


async def _first_turn(provider: ClaudeProvider) -> tuple[ModelRequest, ModelResponse]:
    model = ClaudeModel("claude-opus-4-7", provider=provider)
    first = _ask("Remember PLUM-42.")
    _FakeClaude.scripts.append("reply")
    response = await model.request([first], None, _TOOLS)
    await model.__aexit__()
    assert response.history_digest is not None
    assert (response.provider_details or {})[SESSION_ID_KEY] == "sess-1"
    return first, response


@pytest.mark.asyncio
async def test_a_new_process_resumes_the_saved_session_instead_of_replaying(
    claude: ClaudeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, answered = await _first_turn(claude)
    _saved_transcript(monkeypatch, ["sess-1-m1"])
    _FakeClaude.scripts.append("reply")
    model = ClaudeModel("claude-opus-4-7", provider=claude)
    response = await model.request([first, answered, _ask("What was it?")], None, _TOOLS)
    resumed = _FakeClaude.made[-1]
    assert (resumed.options.resume, resumed.options.fork_session) == ("sess-1", False)
    assert resumed.options.resume_session_at is None
    assert resumed.options.cwd == "/work"
    assert resumed.queries == ["What was it?"]
    assert (response.provider_details or {})[RESUMED_FROM_KEY] == "sess-1"
    await model.__aexit__()


@pytest.mark.asyncio
async def test_a_rewound_history_forks_the_saved_session_at_its_last_shared_message(
    claude: ClaudeProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, answered = await _first_turn(claude)
    _saved_transcript(monkeypatch, ["sess-1-m1", "later-turn-py-rewound-away"])
    _FakeClaude.scripts.append("reply")
    model = ClaudeModel("claude-opus-4-7", provider=claude)
    await model.request([first, answered, _ask("Branch here.")], None, _TOOLS)
    forked = _FakeClaude.made[-1].options
    assert (forked.resume, forked.resume_session_at, forked.fork_session) == (
        "sess-1",
        "sess-1-m1",
        True,
    )
    await model.__aexit__()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["edited", "missing", "refused"])
async def test_resume_falls_back_to_a_bounded_replay_when_it_is_unsafe(
    claude: ClaudeProvider, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    first, answered = await _first_turn(claude)
    _saved_transcript(monkeypatch, None if change == "missing" else ["sess-1-m1"])
    if change == "edited":
        first = _ask("Remember PEAR-7.")
    _FakeClaude.refuse_resume = change == "refused"
    _FakeClaude.scripts.append("reply")
    model = ClaudeModel("claude-opus-4-7", provider=claude)
    await model.request([first, answered, _ask("What was it?")], None, _TOOLS)
    fresh = _FakeClaude.made[-1]
    assert fresh.options.resume is None
    assert str(fresh.queries[0]).startswith("<conversation_history>")
    await model.__aexit__()


@pytest.mark.asyncio
async def test_sdk_errors_end_the_turn_instead_of_hanging(claude: ClaudeProvider) -> None:
    model = ClaudeModel("claude-opus-4-7", provider=claude)
    _FakeClaude.scripts.append("sdk-error")
    with pytest.raises(ModelAPIError):
        async with asyncio.timeout(5):
            await model.request([_ask("hi")], None, _TOOLS)
    await model.__aexit__()


@pytest.mark.asyncio
async def test_bridged_mcp_results_carry_images_as_image_content() -> None:
    async def handler(name: str, arguments: dict[str, object]) -> BridgedToolOutput:
        _ = (name, arguments)
        return "[shot.png]", (("image/png", "iVBORw0KGgo="),), False

    tool = create_bridged_fastmcp_tool(
        name="read_file", description="read", parameters={"type": "object"}, handler=handler
    )
    result = await tool.run({})
    assert [block.type for block in result.content] == ["text", "image"]


@pytest.mark.asyncio
async def test_a_cancelled_acp_prompt_keeps_the_antigravity_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\n", encoding="utf-8")
    sessions: list[str] = []
    prompts: list[list[object]] = []
    cancelled = asyncio.Event()

    class _Conn:
        def __init__(self, client: AntigravityACPClient) -> None:
            self._client = client

        async def initialize(self, **kwargs: object) -> object:
            return kwargs

        async def new_session(self, **kwargs: object) -> object:
            _ = kwargs
            sessions.append("acp-1")
            return SimpleNamespace(session_id="acp-1", config_options=[])

        async def set_config_option(self, **kwargs: object) -> object:
            return kwargs

        async def cancel(self, *, session_id: str) -> object:
            _ = session_id
            cancelled.set()
            return None

        async def prompt(self, *, session_id: str, prompt: list[object]) -> object:
            prompts.append(prompt)
            chunk = acp_schema.TextContentBlock(type="text", text="1 2 3")
            await self._client.session_update(
                session_id,
                acp_schema.AgentMessageChunk(session_update="agent_message_chunk", content=chunk),
            )
            if len(prompts) == 1:
                await cancelled.wait()
                return SimpleNamespace(stop_reason="cancelled", usage=None)
            return SimpleNamespace(stop_reason="end_turn", usage=None)

    @asynccontextmanager
    async def _spawn(client: AntigravityACPClient, *_args: object, **_kwargs: object):
        yield _Conn(client), None

    monkeypatch.setattr("py_agent.providers.google_ai.launch.spawn_acp_agent_process", _spawn)
    model = GoogleAIModel("gemini-4-neon", provider=GoogleAIProvider(cli_path=fake_agy))
    first = _ask("Count to 400.")
    async with model.request_stream([first], None, ModelRequestParameters()) as stream:
        async for _ in stream:
            await stream.cancel()
            break
    steer = _ask("Stop and say READY.")
    ready = await model.request([first, stream.get(), steer], None, ModelRequestParameters())
    assert sessions == ["acp-1"]
    assert ready.provider_details == {ACP_SESSION_ID_KEY: "acp-1"}
    assert [getattr(block, "text", None) for block in prompts[-1]] == ["Stop and say READY."]
    await model.__aexit__()
