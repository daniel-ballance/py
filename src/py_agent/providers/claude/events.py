"""Anthropic SSE event translation into Pydantic AI response stream events."""

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from pydantic_ai.messages import (
    ModelResponseStreamEvent,
    NativeToolCallPart,
    NativeToolReturnPart,
)
lazy from claude_agent_sdk import (
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)

from py_agent._shims.pydantic_ai_slim.parts_manager import ModelResponsePartsManager
from py_agent.providers.claude.settings import CLAUDE_TOOL_TO_NATIVE_KIND


def _index_from_event(ev: Mapping[str, object]) -> int:
    raw = ev.get("index", 0)
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else 0


def emit_content_block_start(
    *,
    parts_manager: ModelResponsePartsManager,
    strip_prefix: Callable[[str], str],
    step_idx: int,
    ev: Mapping[str, object],
    native_block_indices: set[tuple[int, int]],
) -> tuple[bool, list[ModelResponseStreamEvent]]:
    """Translate an Anthropic content_block_start SSE dict into Pydantic AI events."""
    part_key = (step_idx, _index_from_event(ev))
    raw_block = ev.get("content_block")
    block: Mapping[str, object] = raw_block if isinstance(raw_block, Mapping) else {}
    btype = block.get("type")
    if btype == "tool_use":
        raw_name = str(block.get("name") or "")
        if raw_name in CLAUDE_TOOL_TO_NATIVE_KIND:
            native_block_indices.add(part_key)
            return False, []
        call_id = block.get("id")
        events = list(
            parts_manager.handle_tool_call_delta_events(
                vendor_part_id=part_key,
                tool_name=strip_prefix(raw_name),
                args=None,
                tool_call_id=str(call_id) if call_id else None,
            )
        )
        return True, events
    if btype == "text" and block.get("text"):
        return True, list(
            parts_manager.handle_text_delta(vendor_part_id=part_key, content=str(block["text"]))
        )
    if btype == "thinking" and block.get("thinking"):
        return True, list(
            parts_manager.handle_thinking_delta(
                vendor_part_id=part_key, content=str(block["thinking"])
            )
        )
    return False, []


def emit_content_block_delta(
    *,
    parts_manager: ModelResponsePartsManager,
    step_idx: int,
    ev: Mapping[str, object],
    native_block_indices: set[tuple[int, int]],
) -> tuple[bool, list[ModelResponseStreamEvent]]:
    """Translate an Anthropic content_block_delta SSE dict into Pydantic AI events."""
    part_key = (step_idx, _index_from_event(ev))
    raw_delta = ev.get("delta")
    delta: Mapping[str, object] = raw_delta if isinstance(raw_delta, Mapping) else {}
    dtype = delta.get("type")
    if dtype == "text_delta" and delta.get("text"):
        return True, list(
            parts_manager.handle_text_delta(vendor_part_id=part_key, content=str(delta["text"]))
        )
    if dtype == "thinking_delta" and delta.get("thinking"):
        return True, list(
            parts_manager.handle_thinking_delta(
                vendor_part_id=part_key, content=str(delta["thinking"])
            )
        )
    if dtype == "signature_delta" and delta.get("signature"):
        return True, list(
            parts_manager.handle_thinking_delta(
                vendor_part_id=part_key, signature=str(delta["signature"])
            )
        )
    if dtype == "input_json_delta" and delta.get("partial_json"):
        if part_key in native_block_indices:
            return False, []
        return True, list(
            parts_manager.handle_tool_call_delta_events(
                vendor_part_id=part_key, args=str(delta["partial_json"])
            )
        )
    return False, []


@dataclass(frozen=True, slots=True)
class FallbackContext:
    """Parameters passed when emitting non-streamed AssistantMessage fallback parts."""

    parts_manager: ModelResponsePartsManager
    strip_prefix: Callable[[str], str]
    provider_name: str
    step_idx: int
    saw_stream_deltas: bool
    native_call_ids: dict[str, str]


def emit_assistant_fallback_parts(
    ctx: FallbackContext,
    content: Sequence[object],
) -> Iterator[ModelResponseStreamEvent]:
    """Emit native tool calls plus non-streamed fallback blocks from AssistantMessage."""
    for block in content:
        if isinstance(block, ToolUseBlock) and block.name in CLAUDE_TOOL_TO_NATIVE_KIND:
            native_kind = CLAUDE_TOOL_TO_NATIVE_KIND[block.name]
            ctx.native_call_ids[block.id] = native_kind
            yield ctx.parts_manager.handle_part(
                vendor_part_id=f"native-call:{block.id}",
                part=NativeToolCallPart(
                    tool_name=native_kind,
                    args=block.input,
                    tool_call_id=block.id,
                    provider_name=ctx.provider_name,
                ),
            )
    if ctx.saw_stream_deltas:
        return
    for idx, block in enumerate(content):
        part_key = (ctx.step_idx, idx)
        if isinstance(block, ThinkingBlock):
            yield from ctx.parts_manager.handle_thinking_delta(
                vendor_part_id=part_key, content=block.thinking, signature=block.signature
            )
        elif isinstance(block, TextBlock):
            yield from ctx.parts_manager.handle_text_delta(
                vendor_part_id=part_key, content=block.text
            )
        elif isinstance(block, ToolUseBlock) and block.name not in CLAUDE_TOOL_TO_NATIVE_KIND:
            yield from ctx.parts_manager.handle_tool_call_delta_events(
                vendor_part_id=part_key,
                tool_name=ctx.strip_prefix(block.name),
                args=json.dumps(block.input, ensure_ascii=False),
                tool_call_id=block.id,
            )


def extract_bridged_tool_calls(
    content: Sequence[object],
    mcp_prefix: str,
) -> list[tuple[str, str, dict[str, object]]]:
    """Return `(id, raw_name, input)` tuples for bridged MCP ToolUseBlocks."""
    return [
        (block.id, block.name, dict(block.input))
        for block in content
        if isinstance(block, ToolUseBlock) and block.name.startswith(mcp_prefix)
    ]


def has_tool_result_blocks(content: object) -> bool:
    """Return True when a Claude UserMessage contains at least one ToolResultBlock."""
    return isinstance(content, list) and any(isinstance(b, ToolResultBlock) for b in content)


def emit_native_tool_returns(
    *,
    parts_manager: ModelResponsePartsManager,
    provider_name: str,
    content: object,
    native_call_ids: dict[str, str],
) -> Iterator[ModelResponseStreamEvent]:
    """Emit NativeToolReturnParts for Claude Code native web tool results."""
    if not isinstance(content, list):
        return
    for block in content:
        if isinstance(block, ToolResultBlock) and block.tool_use_id in native_call_ids:
            native_kind = native_call_ids[block.tool_use_id]
            yield parts_manager.handle_part(
                vendor_part_id=f"native-ret:{block.tool_use_id}",
                part=NativeToolReturnPart(
                    tool_name=native_kind,
                    content=block.content if block.content is not None else "",
                    tool_call_id=block.tool_use_id,
                    outcome="failed" if block.is_error else "success",
                    provider_name=provider_name,
                ),
            )
