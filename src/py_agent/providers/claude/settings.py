"""Claude Agent SDK settings resolution, usage tracking, and stop-reason mapping."""

import tempfile
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic_ai.messages import BinaryContent, FinishReason
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import AbstractNativeTool, WebFetchTool, WebSearchTool
from pydantic_ai.profiles.anthropic import (
    AnthropicThinkingDisplay,
    resolve_anthropic_effort,
    resolve_anthropic_thinking_display,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

_INLINE_SYSTEM_PROMPT_MAX_BYTES = 32_768

CLAUDE_NATIVE_TOOL_MAP: dict[type[AbstractNativeTool], str] = {
    WebSearchTool: "WebSearch",
    WebFetchTool: "WebFetch",
}
CLAUDE_TOOL_TO_NATIVE_KIND: dict[str, str] = {
    "WebSearch": WebSearchTool.kind,
    "WebFetch": WebFetchTool.kind,
}
_STOP_REASON_MAP: dict[str, FinishReason] = {
    "compaction": "stop",
    "end_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "stop_sequence": "stop",
    "tool_use": "tool_call",
    "refusal": "content_filter",
}
_LEGACY_THINKING_BUDGET_MAP: dict[object, int] = {
    True: 10_000,
    "minimal": 1_024,
    "low": 2_048,
    "medium": 10_000,
    "high": 16_384,
    "xhigh": 32_768,
    "max": 32_768,
}
_VALID_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})


@dataclass(frozen=True, slots=True)
class StepBoundary:
    """Sentinel placed on the turn queue when one Pydantic AI model step finishes."""

    turn_complete: bool
    finish_reason: FinishReason = "stop"
    error: str | None = None
    api_error_status: int | None = None


@dataclass(frozen=True, slots=True)
class StreamCancelled:
    """Sentinel enqueued by close_stream() to wake a cancelled stream iterator cleanly."""


def requested_claude_native_tools(
    model_request_parameters: ModelRequestParameters,
) -> tuple[str, ...]:
    """Return sorted Claude built-in web tool names explicitly requested by Pydantic AI."""
    names = {
        CLAUDE_NATIVE_TOOL_MAP[type(tool)]
        for tool in model_request_parameters.native_tools
        if type(tool) in CLAUDE_NATIVE_TOOL_MAP
    }
    return tuple(sorted(names))


def map_stop_reason(stop_reason: str | None, *, default: FinishReason = "stop") -> FinishReason:
    """Map Anthropic stop_reason strings onto Pydantic AI FinishReason literals."""
    if stop_reason is None or len(stop_reason) == 0:
        return default
    return _STOP_REASON_MAP.get(stop_reason, default)


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    return 0


def usage_from_dict(usage: Mapping[str, object] | None) -> RequestUsage:
    """Build a RequestUsage from one Anthropic usage payload."""
    if usage is None or len(usage) == 0:
        return RequestUsage()
    details: dict[str, int] = {}
    thinking_tokens = 0
    output_details = usage.get("output_tokens_details")
    if isinstance(output_details, Mapping):
        raw_thinking = _as_int(output_details.get("thinking_tokens"))
        if raw_thinking > 0:
            thinking_tokens = raw_thinking
            details["thinking_tokens"] = thinking_tokens
    server_tool_use = usage.get("server_tool_use")
    if isinstance(server_tool_use, Mapping):
        raw_searches = _as_int(server_tool_use.get("web_search_requests"))
        if raw_searches > 0:
            details["web_search_requests"] = raw_searches
    return RequestUsage(
        input_tokens=_as_int(usage.get("input_tokens")),
        output_tokens=_as_int(usage.get("output_tokens")),
        cache_write_tokens=_as_int(usage.get("cache_creation_input_tokens")),
        cache_read_tokens=_as_int(usage.get("cache_read_input_tokens")),
        output_reasoning_tokens=thinking_tokens,
        details=details,
    )


@dataclass(slots=True)
class ClaudeUsageTracker:
    """Merge cumulative Anthropic SSE usage per API pass without double-counting."""

    _passes: dict[int, dict[str, object]] = field(default_factory=dict)

    def update(self, pass_index: int, raw_usage: object) -> RequestUsage:
        """Merge raw Anthropic SSE usage dict for pass_index and return combined total."""
        if isinstance(raw_usage, Mapping):
            merged = self._passes.setdefault(pass_index, {})
            for key, value in raw_usage.items():
                if value is not None:
                    merged[str(key)] = value
        return self.total()

    def total(self) -> RequestUsage:
        """Sum usage across all passes in the current step."""
        combined = RequestUsage()
        for raw in self._passes.values():
            combined += usage_from_dict(raw)
        return combined

    @property
    def has_data(self) -> bool:
        """Return True when at least one usage snapshot has been recorded."""
        return len(self._passes) > 0


def _normalize_explicit_effort(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text == "minimal":
        return "low"
    return text if text in _VALID_EFFORTS else None


def _resolve_thinking_config(
    unified_thinking: object,
    *,
    prof: Mapping[str, object],
    display: AnthropicThinkingDisplay | None,
) -> dict[str, object] | None:
    supports_adaptive = bool(prof.get("anthropic_supports_adaptive_thinking", True))
    always_thinks = bool(prof.get("thinking_always_enabled", False))
    if unified_thinking is False:
        if always_thinks:
            cfg: dict[str, object] = {"type": "adaptive"}
            if display is not None:
                cfg["display"] = display
            return cfg
        return {"type": "disabled"}
    if unified_thinking is True or isinstance(unified_thinking, str):
        if supports_adaptive:
            return {"type": "adaptive", "display": display or "summarized"}
        budget = _LEGACY_THINKING_BUDGET_MAP.get(unified_thinking, 10_000)
        return {"type": "enabled", "budget_tokens": budget, "display": display or "summarized"}
    if display is not None and bool(prof.get("thinking_enabled_by_default", False)):
        return {"type": "adaptive", "display": display}
    return None


def resolve_claude_settings(
    model_settings: ModelSettings | None,
    *,
    profile: Mapping[str, object] | None = None,
) -> tuple[str | None, dict[str, object] | None]:
    """Map Pydantic AI ModelSettings into Claude Agent SDK `(effort, thinking)`."""
    if model_settings is None or len(model_settings) == 0:
        return None, None
    prof: Mapping[str, object] = profile or {}
    supports_effort = bool(prof.get("anthropic_supports_effort", True))
    supports_xhigh = bool(prof.get("anthropic_supports_xhigh_effort", False))
    supports_max = bool(prof.get("anthropic_supports_max_effort", True))
    always_thinks = bool(prof.get("thinking_always_enabled", False))

    thinking_summary = model_settings.get("thinking_summary")
    display = resolve_anthropic_thinking_display(
        None,
        thinking_summary if isinstance(thinking_summary, bool) else None,
    )
    unified_thinking = model_settings.get("thinking")
    explicit_effort = model_settings.get("anthropic_effort")
    resolved_effort: str | None = None
    if explicit_effort is not None:
        resolved_effort = _normalize_explicit_effort(explicit_effort)
    elif isinstance(unified_thinking, str) and supports_effort:
        resolved_effort = resolve_anthropic_effort(
            unified_thinking,
            supports_xhigh=supports_xhigh,
            supports_max=supports_max,
        )
    elif unified_thinking is False and always_thinks and supports_effort:
        resolved_effort = "low"

    thinking_cfg = _resolve_thinking_config(unified_thinking, prof=prof, display=display)
    return resolved_effort, thinking_cfg


def prepare_system_prompt_option(
    instructions: str,
) -> tuple[str | dict[str, str], tempfile.TemporaryDirectory[str] | None]:
    """Return inline text or a temporary prompt-file descriptor for large system prompts."""
    text = instructions or "You are a helpful assistant."
    if len(text.encode("utf-8")) <= _INLINE_SYSTEM_PROMPT_MAX_BYTES:
        return text, None
    prompt_dir = tempfile.TemporaryDirectory(prefix="py-claude-prompt-")
    prompt_path = Path(prompt_dir.name) / "system_prompt.txt"
    prompt_path.write_text(text, encoding="utf-8")
    return {"type": "file", "path": str(prompt_path)}, prompt_dir


def build_multimodal_query_stream(
    prompt: str,
    attachments: Sequence[BinaryContent],
) -> AsyncIterator[dict[str, object]] | None:
    """Return an Anthropic multimodal user-message async iterator when attachments are present."""
    blocks = build_multimodal_blocks(prompt, attachments) if len(attachments) > 0 else []
    if len(blocks) == 0:
        return None

    async def _stream() -> AsyncIterator[dict[str, object]]:
        yield {
            "type": "user",
            "message": {"role": "user", "content": blocks},
            "parent_tool_use_id": None,
        }

    return _stream()


def extract_stream_stop_reason(event: Mapping[str, object]) -> str | None:
    """Extract stop_reason from an Anthropic message_delta SSE payload, if present."""
    delta = event.get("delta")
    if (
        event.get("type") == "message_delta"
        and isinstance(delta, Mapping)
        and isinstance(delta.get("stop_reason"), str)
    ):
        return delta["stop_reason"]
    return None


def format_result_error(
    *,
    is_error: bool,
    errors: Sequence[str] | None,
    result: str | None,
) -> str | None:
    """Extract a human-readable error message from a Claude SDK ResultMessage."""
    if not is_error:
        return None
    if errors is not None and len(errors) > 0:
        return "; ".join(errors)
    return result


def build_multimodal_blocks(
    prompt: str,
    attachments: Sequence[BinaryContent],
) -> list[dict[str, object]]:
    """Build Anthropic multimodal content blocks for image and PDF attachments."""
    blocks: list[dict[str, object]] = []
    if len(prompt.strip()) > 0:
        blocks.append({"type": "text", "text": prompt})
    for att in attachments:
        if att.media_type in ("image/png", "image/jpeg", "image/webp", "image/gif"):
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": att.media_type,
                        "data": att.base64,
                    },
                }
            )
        elif att.media_type == "application/pdf":
            blocks.append(
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": att.media_type,
                        "data": att.base64,
                    },
                }
            )
    return blocks
