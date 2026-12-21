"""Tests for the Claude subscription provider (Agent SDK + FastMCP bridge)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UserError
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
from pydantic_ai.native_tools import WebFetchTool, WebSearchTool
from pydantic_ai.settings import ModelSettings

from py_agent._shims.pydantic_ai_slim.parts_manager import ModelResponsePartsManager
from py_agent.config import PySettings
from py_agent.providers.claude.auth import is_claude_authenticated, resolve_claude_binary
from py_agent.providers.claude.auth import subprocess_env as claude_subprocess_env
from py_agent.providers.claude.events import (
    FallbackContext,
    emit_assistant_fallback_parts,
    emit_content_block_delta,
    emit_content_block_start,
    emit_native_tool_returns,
    extract_bridged_tool_calls,
    has_tool_result_blocks,
)
from py_agent.providers.claude.model import ClaudeModel
from py_agent.providers.claude.provider import ClaudeProvider
from py_agent.providers.claude.session import ClaudeSession
from py_agent.providers.claude.settings import (
    ClaudeUsageTracker,
    StepBoundary,
    StreamCancelled,
    build_multimodal_blocks,
    build_multimodal_query_stream,
    extract_stream_stop_reason,
    format_result_error,
    prepare_system_prompt_option,
    requested_claude_native_tools,
    resolve_claude_settings,
    usage_from_dict,
)
from py_agent.providers.claude.settings import map_stop_reason as claude_map_stop_reason

if TYPE_CHECKING:
    from pathlib import Path


def test_claude_auth_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    resolved = resolve_claude_binary(cli_path=fake_bin)
    assert resolved.path == fake_bin
    assert resolved.source == "configured"

    with pytest.raises(UserError, match="does not exist"):
        resolve_claude_binary(cli_path=tmp_path / "missing-claude")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-secret")
    env = claude_subprocess_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert "ANTHROPIC_AUTH_TOKEN" not in env

    monkeypatch.setenv("HOME", str(tmp_path))
    assert is_claude_authenticated() is False
    cred_dir = tmp_path / ".claude"
    cred_dir.mkdir()
    (cred_dir / ".credentials.json").write_text(json.dumps({"oauth": {}}), encoding="utf-8")
    assert is_claude_authenticated() is True


def test_claude_settings_and_usage() -> None:
    assert requested_claude_native_tools(
        ModelRequestParameters(native_tools=[WebFetchTool(), WebSearchTool()])
    ) == ("WebFetch", "WebSearch")
    assert claude_map_stop_reason("max_tokens") == "length"
    assert claude_map_stop_reason("tool_use") == "tool_call"
    assert claude_map_stop_reason(None) == "stop"

    usage = usage_from_dict(
        {
            "input_tokens": 100,
            "output_tokens": 40,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 50,
            "output_tokens_details": {"thinking_tokens": 12},
            "server_tool_use": {"web_search_requests": 2},
        }
    )
    assert usage.input_tokens == 100
    assert usage.output_reasoning_tokens == 12
    assert usage.details["web_search_requests"] == 2

    tracker = ClaudeUsageTracker()
    assert tracker.has_data is False
    tracker.update(1, {"input_tokens": 10, "output_tokens": 5})
    tracker.update(1, {"output_tokens": 8})
    tracker.update(2, {"input_tokens": 20, "output_tokens": 4})
    assert tracker.has_data is True
    assert tracker.total().input_tokens == 30
    assert tracker.total().output_tokens == 12

    effort, thinking = resolve_claude_settings(
        ModelSettings(thinking="high"),
        profile={"anthropic_supports_adaptive_thinking": True, "anthropic_supports_effort": True},
    )
    assert effort == "high"
    assert thinking == {"type": "adaptive", "display": "summarized"}

    _, legacy_thinking = resolve_claude_settings(
        ModelSettings(thinking="low"),
        profile={"anthropic_supports_adaptive_thinking": False},
    )
    assert legacy_thinking == {"type": "enabled", "budget_tokens": 2048, "display": "summarized"}

    _, disabled = resolve_claude_settings(ModelSettings(thinking=False), profile={})
    assert disabled == {"type": "disabled"}

    inline, tmp_dir = prepare_system_prompt_option("short")
    assert inline == "short"
    assert tmp_dir is None
    big_opt, big_dir = prepare_system_prompt_option("x" * 40_000)
    assert isinstance(big_opt, dict)
    assert big_opt["type"] == "file"
    assert big_dir is not None
    big_dir.cleanup()

    blocks = build_multimodal_blocks(
        "look",
        [
            BinaryContent(data=b"img", media_type="image/png"),
            BinaryContent(data=b"pdf", media_type="application/pdf"),
        ],
    )
    assert [b["type"] for b in blocks] == ["text", "image", "document"]
    assert (
        extract_stream_stop_reason({"type": "message_delta", "delta": {"stop_reason": "end_turn"}})
        == "end_turn"
    )
    assert format_result_error(is_error=True, errors=["boom"], result=None) == "boom"
    assert format_result_error(is_error=False, errors=None, result="ok") is None


@pytest.mark.asyncio
async def test_claude_events_and_fallback_translation() -> None:
    stream = build_multimodal_query_stream(
        "hi", [BinaryContent(data=b"img", media_type="image/png")]
    )
    assert stream is not None
    items = [item async for item in stream]
    assert items[0]["type"] == "user"

    pm = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    native_idx: set[tuple[int, int]] = set()
    emitted, _ = emit_content_block_start(
        parts_manager=pm,
        strip_prefix=lambda s: s.removeprefix("mcp__py__"),
        step_idx=1,
        ev={"index": 0, "content_block": {"type": "thinking", "thinking": "hmm"}},
        native_block_indices=native_idx,
    )
    assert emitted is True
    emit_content_block_delta(
        parts_manager=pm,
        step_idx=1,
        ev={"index": 0, "delta": {"type": "signature_delta", "signature": "sig1"}},
        native_block_indices=native_idx,
    )
    emit_content_block_start(
        parts_manager=pm,
        step_idx=1,
        strip_prefix=lambda s: s.removeprefix("mcp__py__"),
        ev={"index": 1, "content_block": {"type": "text", "text": "hello "}},
        native_block_indices=native_idx,
    )
    emit_content_block_delta(
        parts_manager=pm,
        step_idx=1,
        ev={"index": 1, "delta": {"type": "text_delta", "text": "world"}},
        native_block_indices=native_idx,
    )
    emit_content_block_start(
        parts_manager=pm,
        step_idx=1,
        strip_prefix=lambda s: s.removeprefix("mcp__py__"),
        ev={"index": 2, "content_block": {"type": "tool_use", "id": "t1", "name": "mcp__py__run"}},
        native_block_indices=native_idx,
    )
    emit_content_block_delta(
        parts_manager=pm,
        step_idx=1,
        ev={"index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"x": 1}'}},
        native_block_indices=native_idx,
    )
    emit_content_block_start(
        parts_manager=pm,
        step_idx=1,
        strip_prefix=lambda s: s,
        ev={"index": 3, "content_block": {"type": "tool_use", "id": "ws1", "name": "WebSearch"}},
        native_block_indices=native_idx,
    )
    assert (1, 3) in native_idx

    parts = pm.get_parts()
    assert any(isinstance(p, ThinkingPart) and p.signature == "sig1" for p in parts)
    assert any(isinstance(p, TextPart) and p.content == "hello world" for p in parts)
    assert any(isinstance(p, ToolCallPart) and p.tool_name == "run" for p in parts)

    pm2 = ModelResponsePartsManager(model_request_parameters=ModelRequestParameters())
    native_ids: dict[str, str] = {}
    fallback_blocks = [
        ThinkingBlock(thinking="plan", signature="s"),
        TextBlock(text="answer"),
        ToolUseBlock(id="n1", name="WebSearch", input={"query": "py"}),
        ToolUseBlock(id="b1", name="mcp__py__ls", input={"path": "."}),
    ]
    ctx = FallbackContext(
        parts_manager=pm2,
        strip_prefix=lambda s: s.removeprefix("mcp__py__"),
        provider_name="claude",
        step_idx=1,
        saw_stream_deltas=False,
        native_call_ids=native_ids,
    )
    list(emit_assistant_fallback_parts(ctx, fallback_blocks))
    list(
        emit_native_tool_returns(
            parts_manager=pm2,
            provider_name="claude",
            content=[ToolResultBlock(tool_use_id="n1", content="hits", is_error=False)],
            native_call_ids=native_ids,
        )
    )
    assert any(isinstance(p, NativeToolCallPart) for p in pm2.get_parts())
    assert any(isinstance(p, NativeToolReturnPart) for p in pm2.get_parts())
    assert extract_bridged_tool_calls(fallback_blocks, "mcp__py__") == [
        ("b1", "mcp__py__ls", {"path": "."})
    ]
    assert has_tool_result_blocks([ToolResultBlock(tool_use_id="n1", content="ok")]) is True


@pytest.mark.asyncio
async def test_claude_model_streaming_and_errors(tmp_path: Path) -> None:
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    provider = ClaudeProvider(cli_path=fake_bin)
    assert provider.name == "claude"
    assert provider.canonical_system == "anthropic"
    assert provider.model_profile("claude-opus-4-7") is not None

    model = ClaudeModel("claude-opus-4-7", provider=provider)
    session = model._claude_session
    assert isinstance(session, ClaudeSession)
    assert WebSearchTool in ClaudeModel.supported_native_tools()

    await session._dispatch_message(
        StreamEvent(
            uuid="u1",
            session_id="s1",
            event={
                "type": "message_start",
                "message": {"id": "msg_1", "usage": {"input_tokens": 5, "output_tokens": 1}},
            },
        ),
        "mcp__py__",
        None,
    )
    await session._dispatch_message(
        StreamEvent(
            uuid="u2",
            session_id="s1",
            event={
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": "Hi"},
            },
        ),
        "mcp__py__",
        None,
    )
    await session._dispatch_message(
        StreamEvent(
            uuid="u3",
            session_id="s1",
            event={
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": " there"},
            },
        ),
        "mcp__py__",
        None,
    )
    session.native_call_ids["n1"] = "web_search"
    await session._dispatch_message(
        UserMessage(
            content=[ToolResultBlock(tool_use_id="n1", content="found", is_error=False)],
            uuid="u4",
        ),
        "mcp__py__",
        None,
    )
    await session._dispatch_message(
        ResultMessage(
            subtype="success",
            duration_ms=10,
            duration_api_ms=5,
            is_error=False,
            num_turns=1,
            session_id="s1",
            stop_reason="end_turn",
        ),
        "mcp__py__",
        None,
    )
    streamed = model._build_streamed_response(ModelRequestParameters())
    async for _ in streamed:
        pass
    assert streamed.get().text == "Hi there"
    native = streamed.get().parts[-1]
    assert isinstance(native, NativeToolReturnPart)
    assert native.tool_call_id == "n1"
    assert native.content == "found"
    assert streamed.provider_response_id == "msg_1"

    await session._queue.put(
        StepBoundary(
            turn_complete=True, finish_reason="error", error="rate limit", api_error_status=429
        )
    )
    err_stream = model._build_streamed_response(ModelRequestParameters())
    with pytest.raises(ModelHTTPError):
        async for _ in err_stream:
            pass

    await session._queue.put(StepBoundary(turn_complete=True, finish_reason="error", error="boom"))
    err_stream2 = model._build_streamed_response(ModelRequestParameters())
    with pytest.raises(ModelAPIError):
        async for _ in err_stream2:
            pass

    await session.cancel_stream()
    assert isinstance(await session.next_event(), StreamCancelled)
    await session.reset()


@pytest.mark.asyncio
@pytest.mark.parametrize("fast_mode", [None, False, True])
async def test_claude_session_full_turn_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fast_mode: bool | None
) -> None:
    fake_bin = tmp_path / "claude"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    class _FakeSDKClient:
        def __init__(self, *, options: ClaudeAgentOptions) -> None:
            if fast_mode is None:
                assert options.settings is None
            else:
                assert options.settings is not None
                assert json.loads(options.settings) == {"fastMode": fast_mode}
            assert options.setting_sources == []
            assert options.tools == []
            self.options = options
            self.queries: list[object] = []

        async def connect(self) -> None:
            return None

        async def disconnect(self) -> None:
            return None

        async def interrupt(self) -> None:
            return None

        async def query(self, prompt: object) -> None:
            self.queries.append(prompt)

        async def receive_response(self):
            yield StreamEvent(
                uuid="u1",
                session_id="s1",
                event={
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 5},
                },
            )
            yield AssistantMessage(
                content=[TextBlock(text="done")],
                model="claude-opus-4-7",
                stop_reason="end_turn",
            )
            yield ResultMessage(
                subtype="success",
                duration_ms=10,
                duration_api_ms=5,
                is_error=False,
                num_turns=1,
                session_id="s1",
                stop_reason="end_turn",
            )

    monkeypatch.setattr("py_agent.providers.claude.session.ClaudeSDKClient", _FakeSDKClient)
    settings = (
        None
        if fast_mode is None
        else PySettings(model_overrides={"claude:claude-opus-4-7": {"fast_mode": fast_mode}})
    )
    provider = ClaudeProvider(cli_path=fake_bin, settings=settings)
    model = ClaudeModel("claude-opus-4-7", provider=provider)
    req = ModelRequest(parts=[UserPromptPart(content="hello")], conversation_id="conv-c1")
    response = await model.request([req], ModelSettings(thinking="high"), ModelRequestParameters())
    assert response.text == "done"
    await model.__aexit__()
