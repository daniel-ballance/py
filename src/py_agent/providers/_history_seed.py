"""Bounded text transcripts that bring a bridged agent CLI up to date with Py's history.

A bridged backend keeps its own transcript. These helpers render only what it is missing: the
whole history when a fresh process starts with nothing to resume, or just the messages after its
last reply when the backend session is still live or was resumed.

The whole transcript stays within `SEED_MAX_CHARS` (about 100k tokens), dropping the oldest entries
first. Each tool call or result is clipped to `TOOL_ENTRY_MAX_CHARS`, keeping a large file read or
log's head and tail, and each user or assistant message to `TEXT_ENTRY_MAX_CHARS`.
"""

from collections.abc import Sequence

from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from py_agent.providers._common import (
    extract_latest_user_prompt,
    format_user_part,
    serialize_tool_return,
)

SEED_MAX_CHARS = 400_000
TOOL_ENTRY_MAX_CHARS = 8_000
TEXT_ENTRY_MAX_CHARS = 16_000

_SUMMARY_PREFIX = "Conversation summary: "
_RECOVERY_RUN_ID_KEY = "py.recovery_run_id"
_RECOVERY_KEY = "py.recovery"


def clip(text: str, limit: int) -> str:
    """Keep the head and tail of `text` within `limit` characters, marking what was cut."""
    if len(text) <= limit:
        return text
    head = limit * 3 // 4
    tail = limit - head
    return f"{text[:head]}\n[… {len(text) - limit} characters omitted …]\n{text[-tail:]}"


def _request_entries(msg: ModelRequest) -> list[str]:
    lines: list[str] = []
    for part in msg.parts:
        if isinstance(part, UserPromptPart):
            lines.append(f"User: {clip(format_user_part(part), TEXT_ENTRY_MAX_CHARS)}")
        elif isinstance(part, ToolReturnPart):
            payload = serialize_tool_return(part)
            lines.append(
                f"ToolResult({payload.tool_name}): {clip(payload.content, TOOL_ENTRY_MAX_CHARS)}"
            )
        elif isinstance(part, RetryFeedbackPart):
            lines.append(f"Feedback: {clip(part.model_response(), TOOL_ENTRY_MAX_CHARS)}")
    return lines


def _response_entries(msg: ModelResponse) -> list[str]:
    lines: list[str] = []
    for part in msg.parts:
        if isinstance(part, TextPart) and len(part.content) > 0:
            lines.append(f"Assistant: {clip(part.content, TEXT_ENTRY_MAX_CHARS)}")
        elif isinstance(part, ToolCallPart):
            args = clip(part.args_as_json_str(), TOOL_ENTRY_MAX_CHARS)
            lines.append(f"ToolCall({part.tool_name}): {args}")
    return lines


def history_entries(msg: ModelMessage) -> list[str]:
    """Render one message as transcript lines, clipping each oversized entry."""
    lines = [
        f"{_SUMMARY_PREFIX}{part.content}"
        for part in msg.parts
        if isinstance(part, CompactionPart) and part.content is not None
    ]
    if isinstance(msg, ModelRequest):
        lines.extend(_request_entries(msg))
    else:
        lines.extend(_response_entries(msg))
    return lines


def fit_budget(entries: Sequence[str], budget: int = SEED_MAX_CHARS) -> list[str]:
    """Drop the oldest non-summary entries until the transcript fits `budget` characters."""
    total = sum(len(entry) + 1 for entry in entries)
    if total <= budget:
        return list(entries)
    summaries = [entry for entry in entries if entry.startswith(_SUMMARY_PREFIX)]
    rest = [entry for entry in entries if not entry.startswith(_SUMMARY_PREFIX)]
    total = sum(len(entry) + 1 for entry in [*summaries, *rest])
    dropped = 0
    while len(rest) > 1 and total > budget:
        total -= len(rest.pop(0)) + 1
        dropped += 1
    marker = f"[{dropped} earlier entries omitted to fit the context budget]"
    return [*summaries, marker, *rest]


def _wrap(tag: str, entries: Sequence[str], latest: str) -> str:
    lines = [f"<{tag}>", *fit_budget(entries), f"</{tag}>"]
    if len(latest) > 0:
        lines.extend(["", latest])
    return "\n".join(lines)


def _is_recovery_response(msg: ModelMessage) -> bool:
    return (
        isinstance(msg, ModelResponse)
        and isinstance(msg.metadata, dict)
        and (
            msg.metadata.get(_RECOVERY_RUN_ID_KEY) is not None
            or msg.metadata.get(_RECOVERY_KEY) is not None
        )
    )


def serialize_history_seed(messages: Sequence[ModelMessage]) -> str:
    """Serialize prior turns into a bounded transcript for a backend with nothing to resume."""
    if len(messages) <= 1:
        return extract_latest_user_prompt(messages)
    entries = [line for msg in messages[:-1] for line in history_entries(msg)]
    final = messages[-1]
    if isinstance(final, ModelRequest):
        entries.extend(line for line in history_entries(final) if line.startswith("ToolResult("))
    return _wrap("conversation_history", entries, extract_latest_user_prompt(messages))


def last_response_index(messages: Sequence[ModelMessage], provider_name: str) -> int | None:
    """Return the index of the newest response produced by `provider_name`."""
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if isinstance(msg, ModelResponse) and msg.provider_name == provider_name:
            return index
    return None


def _should_render_delta(msg: ModelMessage, provider_name: str) -> bool:
    if isinstance(msg, ModelRequest):
        return True
    if msg.provider_name is not None and msg.provider_name != provider_name:
        return True
    return _is_recovery_response(msg)


def render_turn_prompt(
    messages: Sequence[ModelMessage],
    *,
    since: int | None,
    provider_name: str,
) -> str:
    """Prompt for a backend that has seen `messages[: since + 1]`, carrying only what it missed.

    The backend's own later replies (interrupted partial answers) are already in its transcript,
    so only requests and other models' replies are rendered. When the only new message is the
    user's prompt, the prompt is returned exactly as typed.
    """
    latest = extract_latest_user_prompt(messages)
    if since is None or len(messages) == 0:
        return latest
    entries: list[str] = []
    for msg in messages[since + 1 : -1]:
        if _should_render_delta(msg, provider_name):
            entries.extend(history_entries(msg))
    final = messages[-1]
    if isinstance(final, ModelRequest):
        entries.extend(line for line in history_entries(final) if line.startswith("ToolResult("))
    if len(entries) == 0:
        return latest
    return _wrap("conversation_since_your_last_reply", entries, latest)


def compose_prompt(
    messages: Sequence[ModelMessage],
    *,
    provider_name: str,
    live: bool,
    resumed_after: int | None = None,
) -> str:
    """Send only what the backend lacks: a delta to a live or resumed session, else a replay."""
    if live:
        since = last_response_index(messages, provider_name)
    elif resumed_after is not None:
        since = resumed_after
    else:
        return serialize_history_seed(messages)
    return render_turn_prompt(messages, since=since, provider_name=provider_name)
