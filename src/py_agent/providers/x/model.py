"""Pydantic AI Model for SpaceXSI / xAI Grok models via The X Subscription."""

from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING, Literal

from pydantic_ai.messages import ModelRequest, ModelResponse
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.native_tools import (
    AbstractNativeTool,
    CodeExecutionTool,
    WebSearchTool,
    XSearchTool,
)
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers import Provider
from pydantic_ai.settings import ModelSettings

from py_agent._shims.pydantic_ai_slim.private import (
    disable_responses_websocket,
    serialize_x_native_tools,
)
from py_agent.providers._common import latest_conversation_id
from py_agent.providers.catalog import X_DEFAULT_MODELS
from py_agent.providers.x.provider import XProvider

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from openai.types import responses

DEFAULT_MODELS: tuple[str, ...] = X_DEFAULT_MODELS
_CONV_ID_HEADER = "x-grok-conv-id"


class XModel(OpenAIResponsesModel):
    """Grok model accessed through The X Subscription (`x:<model_name>`)."""

    def __init__(
        self,
        model_name: str,
        *,
        provider: Literal["x"] | Provider[AsyncOpenAI] = "x",
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ) -> None:
        resolved_provider: Provider[AsyncOpenAI] = XProvider() if provider == "x" else provider
        super().__init__(
            model_name,
            provider=resolved_provider,
            profile=profile,
            settings=settings,
        )

    @cached_property
    def profile(self) -> OpenAIModelProfile:
        """Disable Responses WebSocket mode so per-request x-grok-conv-id headers are sent."""
        return disable_responses_websocket(super().profile)

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        """Project stored instruction deltas just as the agent does for ordinary requests."""
        messages = self.prepare_messages(
            request_context.messages, request_context.model_request_parameters
        )
        return await super().compact_messages(
            replace(request_context, messages=messages), instructions=instructions
        )

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Advertise native tools supported by api.x.ai/v1/responses."""
        return frozenset({WebSearchTool, XSearchTool, CodeExecutionTool})

    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Only allowed_domains is forwarded on xAI Responses web_search."""
        if isinstance(native_tool, WebSearchTool):
            return native_tool.restricting_settings - {"allowed_domains"}
        return frozenset()

    def _get_native_tools(
        self,
        model_request_parameters: ModelRequestParameters,
    ) -> list[responses.ToolParam]:
        return serialize_x_native_tools(model_request_parameters.native_tools)

    @property
    def batch_max_requests(self) -> None:
        """Indicate xAI Responses does not expose the OpenAI Batch API."""
        return None

    def _prepare_responses_settings(
        self,
        messages: list[ModelRequest | ModelResponse],
        model_settings: OpenAIResponsesModelSettings,
    ) -> OpenAIResponsesModelSettings:
        session_id = latest_conversation_id(messages)
        if session_id is None:
            return model_settings
        extra_headers = dict(model_settings.get("extra_headers", {}))
        if _CONV_ID_HEADER not in {k.lower() for k in extra_headers}:
            extra_headers[_CONV_ID_HEADER] = session_id
        model_settings["extra_headers"] = extra_headers
        return model_settings
