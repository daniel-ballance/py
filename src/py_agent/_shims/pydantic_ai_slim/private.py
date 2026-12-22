"""SHIM(pydantic-ai-slim): Private OAuth, digest, genai-prices, Claude 5.6, and xAI helpers.

Pydantic AI keeps OAuthCredentialsProvider helpers in a private module, only auto-populates
context_window for built-in providers, and types OpenAIResponsesModel._get_native_tools against
OpenAI's strict ToolParam union (which omits xAI's `x_search` and bare `code_interpreter`).
`pydantic-ai-slim` 2.83.0 and `genai-prices` 0.4.0 do not yet carry dedicated Claude Opus 5.6 /
Sonnet 5.6 profile flags or 1M context-window / list-rate entries, so narrow self-disabling
fallbacks fill those gaps until upstream publishes them.

`pydantic_ai.models._history_digest` is how first-party models decide whether a later request may
continue server-side state from a stored response: the response records a digest of itself and the
history before it, and continuing is safe only while that digest still matches. Bridged backends
need the same guarantee before resuming a saved CLI session, but the module is private.

Remove when: review-by: 2027-06-01
"""

import hmac
import importlib
from collections.abc import Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, cast

lazy from genai_prices.data_snapshot import get_snapshot
lazy from pydantic_ai.exceptions import UserError
lazy from pydantic_ai.messages import ModelMessage, ModelResponse
lazy from pydantic_ai.models import Model
lazy from pydantic_ai.models._history_digest import Hasher, continuation_digest, history_hasher
lazy from pydantic_ai.native_tools import (
    AbstractNativeTool,
    CodeExecutionTool,
    WebSearchTool,
    XSearchTool,
)
lazy from pydantic_ai.profiles import ModelProfile, merge_profile
lazy from pydantic_ai.profiles.anthropic import AnthropicModelProfile
lazy from pydantic_ai.profiles.anthropic import (
    anthropic_model_profile as _upstream_anthropic_model_profile,
)
lazy from pydantic_ai.profiles.grok import grok_model_profile
lazy from pydantic_ai.profiles.openai import (
    OpenAIJsonSchemaTransformer,
    OpenAIModelProfile,
)
lazy from pydantic_ai.providers._oauth_provider import (
    CredentialsRefreshError,
    OAuthCredentialSource,
    OAuthCredentialsProvider,
    jwt_claims,
    jwt_expires_at,
    post_token_request,
)
lazy from pydantic_ai.settings import ModelSettings

if TYPE_CHECKING:
    from openai.types import responses


_ANTHROPIC_5_6_PRICE_FALLBACKS: tuple[tuple[str, str], ...] = (
    ("claude-opus-5-6", "claude-opus-5-5"),
    ("claude-sonnet-5-6", "claude-sonnet-5-5"),
)


def _matches_model_family(model_name: str, base: str) -> bool:
    return model_name == base or model_name.startswith((f"{base}-", f"{base}@"))


def fallback_pricing_model(canonical_provider: str | None, model_name: str) -> str | None:
    """Return a genai-prices twin for Claude 5.6 until genai-prices publishes 5.6 entries."""
    if canonical_provider not in (None, "anthropic"):
        return None
    for prefix, twin in _ANTHROPIC_5_6_PRICE_FALLBACKS:
        if _matches_model_family(model_name, prefix):
            return twin
    return None


def anthropic_5_6_profile_override(
    model_name: str, base: ModelProfile | None = None
) -> ModelProfile | None:
    """Return only Claude 5.6 profile and context-window fields missing upstream, or None."""
    is_opus = _matches_model_family(model_name, "claude-opus-5-6")
    is_sonnet = _matches_model_family(model_name, "claude-sonnet-5-6")
    if not (is_opus or is_sonnet):
        return None
    resolved = _upstream_anthropic_model_profile(model_name) if base is None else base
    override: ModelProfile = {}
    if resolved is not None and not resolved.get("thinking_always_enabled", False):
        if is_opus:
            override = AnthropicModelProfile(
                thinking_always_enabled=True,
                supports_forced_tool_choice=False,
                anthropic_binds_thinking_blocks=True,
                anthropic_disallows_top_effort_when_thinking_disabled=False,
                anthropic_supports_fast_speed=False,
            )
        else:
            override = AnthropicModelProfile(
                thinking_always_enabled=True,
                supports_forced_tool_choice=False,
                anthropic_binds_thinking_blocks=True,
                anthropic_disables_thinking_with_between_tools=False,
                anthropic_disallows_top_effort_when_thinking_disabled=False,
                anthropic_supports_fast_speed=False,
            )
    if (resolved is None or "context_window" not in resolved) and (
        window := lookup_context_window("anthropic", model_name)
    ) is not None:
        override["context_window"] = window
    return override or None


def anthropic_model_profile(model_name: str) -> ModelProfile | None:
    """Return Anthropic ModelProfile with Claude 5.6 flags missing from pydantic-ai-slim 2.83.0."""
    base = _upstream_anthropic_model_profile(model_name)
    override = anthropic_5_6_profile_override(model_name, base)
    return merge_profile(base, override) if override is not None else base


def build_anthropic_5_6_model(
    model_name: str, *, settings: ModelSettings | None = None
) -> Model | None:
    """Build AnthropicModel with Claude 5.6 profile and 1M context-window shims when needed."""
    resolved = _upstream_anthropic_model_profile(model_name)
    override = anthropic_5_6_profile_override(model_name, resolved)
    if override is None:
        return None
    if (
        _matches_model_family(model_name, "claude-sonnet-5-6")
        and resolved is not None
        and not resolved.get("thinking_always_enabled", False)
    ):
        override = merge_profile(
            override,
            AnthropicModelProfile(
                supports_inline_system_prompts=True,
                supports_request_scoped_system_prompts=True,
                supports_mid_conversation_effort=True,
                tool_addition_mode="by_reference",
            ),
        )
    try:
        module = importlib.import_module("pydantic_ai.models.anthropic")
        return cast("Model", module.AnthropicModel(model_name, profile=override, settings=settings))
    except ImportError, UserError:
        return None


def lookup_context_window(canonical_provider: str, model_name: str) -> int | None:
    """Look up a model's context window from genai-prices for custom subscription prefixes."""
    try:
        snapshot = get_snapshot()
    except ImportError, ValueError, RuntimeError:
        return None
    candidates = [model_name]
    if (fallback := fallback_pricing_model(canonical_provider, model_name)) is not None:
        candidates.append(fallback)
    for candidate in candidates:
        try:
            _, model = snapshot.find_provider_model(candidate, None, canonical_provider, None)
        except LookupError, ValueError, RuntimeError:
            continue
        window = model.context_window
        return int(window) if window is not None and window > 0 else None
    return None


def build_x_responses_profile(model_name: str) -> ModelProfile | None:
    """Layer xAI's /v1/responses dialect onto grok_model_profile with typed efforts."""
    grok_profile = grok_model_profile(model_name)
    grok_efforts = frozenset(
        cast(
            "Any",
            grok_profile.get("grok_reasoning_efforts", frozenset())
            if grok_profile is not None
            else frozenset(),
        )
    )
    unsupported: tuple[str, ...] = ("presence_penalty", "frequency_penalty")
    if grok_profile is not None and not grok_profile.get("grok_supports_stop_sequences", True):
        unsupported = (*unsupported, "stop_sequences")
    responses_profile = OpenAIModelProfile(
        json_schema_transformer=OpenAIJsonSchemaTransformer,
        openai_supports_reasoning=False,
        openai_supports_minimal_reasoning_effort=False,
        openai_supports_reasoning_effort_none="none" in grok_efforts,
        openai_supports_encrypted_reasoning_content=len(grok_efforts) > 0,
        openai_unsupported_model_settings=unsupported,
        openai_supports_batch_api=False,
        openai_supports_input_token_counting=False,
        openai_responses_supports_websocket=False,
        openai_responses_rejects_cut_off_reasoning=False,
        openai_chat_supports_allowed_tools=False,
        supports_inline_system_prompts=False,
        supports_compaction_on_demand=True,
        compaction_instructions="system_prompt",
        rejects_unpaired_tool_calls=True,
        tool_addition_mode=None,
        tool_deferral_mode=None,
    )
    if len(grok_efforts) > 0:
        responses_profile["openai_reasoning_efforts"] = grok_efforts
    window = lookup_context_window("xai", model_name)
    if window is not None:
        responses_profile["context_window"] = window
    return merge_profile(grok_profile, responses_profile)


def disable_responses_websocket(base_profile: ModelProfile) -> OpenAIModelProfile:
    """Return an OpenAIModelProfile with Responses WebSocket transport disabled."""
    return cast(
        "OpenAIModelProfile",
        merge_profile(base_profile, OpenAIModelProfile(openai_responses_supports_websocket=False)),
    )


def _serialize_x_search(tool: XSearchTool) -> dict[str, object]:
    param: dict[str, object] = {"type": "x_search"}
    if tool.allowed_x_handles is not None and len(tool.allowed_x_handles) > 0:
        param["allowed_x_handles"] = list(tool.allowed_x_handles)
    if tool.excluded_x_handles is not None and len(tool.excluded_x_handles) > 0:
        param["excluded_x_handles"] = list(tool.excluded_x_handles)
    if tool.from_date is not None:
        param["from_date"] = (
            tool.from_date.isoformat()
            if isinstance(tool.from_date, (date, datetime))
            else str(tool.from_date)
        )
    if tool.to_date is not None:
        param["to_date"] = (
            tool.to_date.isoformat()
            if isinstance(tool.to_date, (date, datetime))
            else str(tool.to_date)
        )
    if tool.enable_image_understanding:
        param["enable_image_understanding"] = True
    if tool.enable_video_understanding:
        param["enable_video_understanding"] = True
    return param


def serialize_x_native_tools(
    native_tools: tuple[AbstractNativeTool, ...] | list[AbstractNativeTool],
) -> list[responses.ToolParam]:
    """Serialize Pydantic AI native tools into xAI Responses ToolParam dicts."""
    result: list[responses.ToolParam] = []
    for tool in native_tools:
        if isinstance(tool, WebSearchTool):
            w_param: dict[str, object] = {"type": "web_search"}
            if tool.allowed_domains is not None and len(tool.allowed_domains) > 0:
                w_param["filters"] = {"allowed_domains": list(tool.allowed_domains)}
            if tool.user_location is not None and len(tool.user_location) > 0:
                w_param["user_location"] = {"type": "approximate", **tool.user_location}
            result.append(cast("responses.ToolParam", w_param))
        elif isinstance(tool, XSearchTool):
            result.append(cast("responses.ToolParam", _serialize_x_search(tool)))
        elif isinstance(tool, CodeExecutionTool):
            result.append(cast("responses.ToolParam", {"type": "code_interpreter"}))
        else:
            msg = f"`{tool.__class__.__name__}` is not supported by `XModel`."
            raise UserError(msg)
    return result


type AnyRunContext = Any


def digest_history(history: Sequence[ModelMessage]) -> Hasher:
    """Digest the messages a response is created from, excluding app-only metadata."""
    return history_hasher(history, None)


def response_digest(history: Hasher, response: ModelResponse, continuation_id: str) -> str:
    """Digest `response` after `history`, bound to the backend id it can be resumed by."""
    return continuation_digest(history, response.parts, continuation_id)


def response_digest_matches(
    history: Sequence[ModelMessage],
    response: ModelResponse,
    continuation_id: str,
) -> bool:
    """Return True while `response` and everything before it are unchanged since it was made."""
    recorded = response.history_digest
    if recorded is None:
        return False
    expected = response_digest(digest_history(history), response, continuation_id)
    return hmac.compare_digest(recorded.encode(), expected.encode())


__all__ = [
    "AnyRunContext",
    "CredentialsRefreshError",
    "Hasher",
    "OAuthCredentialSource",
    "OAuthCredentialsProvider",
    "anthropic_5_6_profile_override",
    "anthropic_model_profile",
    "build_anthropic_5_6_model",
    "build_x_responses_profile",
    "digest_history",
    "disable_responses_websocket",
    "fallback_pricing_model",
    "jwt_claims",
    "jwt_expires_at",
    "lookup_context_window",
    "post_token_request",
    "response_digest",
    "response_digest_matches",
    "serialize_x_native_tools",
]
