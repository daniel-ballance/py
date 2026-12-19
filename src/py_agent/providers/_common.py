"""Shared provider helpers using only stdlib, httpx2, and core pydantic_ai."""

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass

import anyio
import httpx2
from pydantic_ai.messages import (
    BinaryContent,
    CompactionPart,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_HTTP_CONNECT_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True, slots=True)
class ToolResultPayload:
    """Serialized tool return passed back through a bridged MCP tool handler."""

    tool_name: str
    content: str
    is_error: bool = False
    tool_call_id: str | None = None


@asynccontextmanager
async def managed_async_http_client(
    existing: httpx2.AsyncClient | None = None,
    *,
    request_timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    connect_timeout: float = DEFAULT_HTTP_CONNECT_TIMEOUT_SECONDS,
) -> AsyncGenerator[httpx2.AsyncClient]:
    """Yield an existing httpx2 client or manage a fresh client with explicit timeouts."""
    if existing is not None:
        yield existing
        return
    async with httpx2.AsyncClient(
        timeout=httpx2.Timeout(request_timeout, connect=connect_timeout),
    ) as client:
        yield client


def serialize_tool_return(part: ToolReturnPart) -> ToolResultPayload:
    """Convert a Pydantic AI ToolReturnPart into a plain-text ToolResultPayload."""
    content = part.content
    if isinstance(content, str):
        text = content
    elif isinstance(content, (dict, list, int, float, bool)) or content is None:
        text = json.dumps(content, ensure_ascii=False, default=str)
    else:
        text = part.model_response_str()
    return ToolResultPayload(
        tool_name=part.tool_name,
        content=text,
        is_error=part.outcome != "success",
        tool_call_id=part.tool_call_id,
    )


def bridge_tool_definitions(
    model_request_parameters: ModelRequestParameters,
) -> list[ToolDefinition]:
    """Return active tool definitions for a bridged provider."""
    return [
        *model_request_parameters.declared_function_tools,
        *model_request_parameters.output_tools,
    ]


def extract_instructions(
    messages: Sequence[ModelMessage],
    instruction_parts: Sequence[InstructionPart] | None = None,
) -> str:
    """Collect and deduplicate Pydantic AI system instructions and standing system prompts."""
    chunks: list[str] = []
    if instruction_parts is not None:
        chunks.extend(part.content for part in instruction_parts if len(part.content) > 0)
    else:
        chunks.extend(
            msg.instructions
            for msg in messages
            if isinstance(msg, ModelRequest) and msg.instructions is not None
        )
    for msg in messages:
        if isinstance(msg, ModelRequest):
            chunks.extend(
                part.content
                for part in msg.parts
                if isinstance(part, SystemPromptPart) and len(part.content) > 0
            )
    deduped = list(dict.fromkeys(chunks))
    return "\n\n".join(deduped)


def format_user_part(part: UserPromptPart) -> str:
    """Flatten a UserPromptPart into plain text for prompt-driven agentic backends."""
    content = part.content
    if isinstance(content, str):
        return content
    chunks: list[str] = []
    for item in content:
        if isinstance(item, str):
            chunks.append(item)
        elif isinstance(item, TextContent):
            chunks.append(item.content)
        elif isinstance(item, BinaryContent):
            chunks.append(f"[Attachment: {item.media_type}, {len(item.data)} bytes]")
        else:
            chunks.append(f"[{type(item).__name__}]")
    return "\n".join(chunks)


def extract_latest_user_attachments(messages: Sequence[ModelMessage]) -> list[BinaryContent]:
    """Return any BinaryContent attachments from the final ModelRequest."""
    if len(messages) == 0 or not isinstance(messages[-1], ModelRequest):
        return []
    attachments: list[BinaryContent] = []
    for part in messages[-1].parts:
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
            attachments.extend(item for item in part.content if isinstance(item, BinaryContent))
    return attachments


def extract_latest_tool_returns(messages: Sequence[ModelMessage]) -> list[ToolResultPayload]:
    """Return serialized tool results from the final ModelRequest, if any."""
    if len(messages) == 0 or not isinstance(messages[-1], ModelRequest):
        return []
    return [
        serialize_tool_return(part)
        for part in messages[-1].parts
        if isinstance(part, ToolReturnPart) and len(part.tool_name) > 0
    ]


def extract_latest_user_prompt(messages: Sequence[ModelMessage]) -> str:
    """Extract the latest user prompt text from the final ModelRequest."""
    if len(messages) == 0 or not isinstance(messages[-1], ModelRequest):
        return ""
    texts: list[str] = []
    for part in messages[-1].parts:
        if isinstance(part, UserPromptPart):
            texts.append(format_user_part(part))
        elif isinstance(part, RetryFeedbackPart):
            texts.append(part.model_response())
    return "\n\n".join(text for text in texts if len(text) > 0)


def _format_history_message(msg: ModelMessage) -> list[str]:
    lines = [
        f"Conversation summary: {part.content}"
        for part in msg.parts
        if isinstance(part, CompactionPart) and part.content is not None
    ]
    if isinstance(msg, ModelRequest):
        for part in msg.parts:
            if isinstance(part, UserPromptPart):
                lines.append(f"User: {format_user_part(part)}")
            elif isinstance(part, ToolReturnPart):
                payload = serialize_tool_return(part)
                lines.append(f"ToolResult({payload.tool_name}): {payload.content}")
            elif isinstance(part, RetryFeedbackPart):
                lines.append(f"Feedback: {part.model_response()}")
    elif isinstance(msg, ModelResponse):
        for part in msg.parts:
            if isinstance(part, TextPart) and len(part.content) > 0:
                lines.append(f"Assistant: {part.content}")
            elif isinstance(part, ToolCallPart):
                lines.append(f"ToolCall({part.tool_name}): {part.args_as_json_str()}")
    return lines


def serialize_history_seed(messages: Sequence[ModelMessage]) -> str:
    """Serialize prior turns into a compact transcript when seeding a fresh backend session."""
    if len(messages) <= 1:
        return extract_latest_user_prompt(messages)
    lines: list[str] = ["<conversation_history>"]
    for msg in messages[:-1]:
        lines.extend(_format_history_message(msg))
    lines.append("</conversation_history>")
    latest = extract_latest_user_prompt(messages)
    if len(latest) > 0:
        lines.extend(["", latest])
    return "\n".join(lines)


def latest_conversation_id(messages: Sequence[ModelMessage]) -> str | None:
    """Return the most recent non-None conversation_id present in messages."""
    return next(
        (m.conversation_id for m in reversed(messages) if m.conversation_id is not None),
        None,
    )


def drain_queue[T](queue: asyncio.Queue[T]) -> None:
    """Empty all queued items without blocking."""
    while not queue.empty():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            break


async def shielded_reset(reset_fn: Callable[[], Awaitable[None]]) -> None:
    """Run an async teardown coroutine to completion before re-raising cancellation."""

    async def _run() -> None:
        await reset_fn()

    cleanup = asyncio.create_task(_run())
    cancelled: asyncio.CancelledError | None = None
    with anyio.CancelScope(shield=True):
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as exc:
                cancelled = exc
        cleanup.result()
    if cancelled is not None:
        raise cancelled
