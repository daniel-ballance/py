"""Pydantic AI Model driving Google Antigravity (`agy acp`) via ACP + FastMCP."""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import TracebackType
from typing import Literal, Self

from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelResponseStreamEvent, NativeToolCallPart, NativeToolReturnPart
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.native_tools import AbstractNativeTool, WebSearchTool
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.settings import ModelSettings

from py_agent.providers._bridged_model import BridgedAgentModel, BridgedStreamedResponse
from py_agent.providers.catalog import GOOGLE_AI_DEFAULT_MODELS
from py_agent.providers.google_ai.events import (
    NativeToolCallEvent,
    NativeToolReturnEvent,
    StepBoundary,
    StreamCancelled,
    TextChunkEvent,
    ThoughtChunkEvent,
    ToolCallEvent,
    UsageEvent,
)
from py_agent.providers.google_ai.launch import discard_warm, prewarm
from py_agent.providers.google_ai.provider import GoogleAIProvider
from py_agent.providers.google_ai.session import ACP_SESSION_ID_KEY, AntigravityACPSession

DEFAULT_MODELS: tuple[str, ...] = GOOGLE_AI_DEFAULT_MODELS


@dataclass(kw_only=True)
class _GoogleAIStreamedResponse(BridgedStreamedResponse):
    """Streams ACP session_update notifications into Pydantic AI response parts."""

    _session: AntigravityACPSession

    async def close_stream(self) -> None:
        await self._session.cancel_stream()

    def _translate_item(
        self,
        item: object,
        segment: int,
    ) -> tuple[int, list[ModelResponseStreamEvent]]:
        if isinstance(item, ThoughtChunkEvent):
            events = list(
                self.parts_manager.handle_thinking_delta(
                    vendor_part_id=("thought", segment), content=item.text
                )
            )
            return segment, events
        if isinstance(item, TextChunkEvent):
            events = list(
                self.parts_manager.handle_text_delta(
                    vendor_part_id=("text", segment), content=item.text
                )
            )
            return segment, events
        if isinstance(item, NativeToolCallEvent):
            part = NativeToolCallPart(
                tool_name=item.tool_name,
                args=item.args,
                tool_call_id=item.tool_call_id,
                provider_name=self._provider_name,
            )
            ev = self.parts_manager.handle_part(
                vendor_part_id=f"native-call:{item.tool_call_id}", part=part
            )
            return segment + 1, [ev]
        if isinstance(item, NativeToolReturnEvent):
            part = NativeToolReturnPart(
                tool_name=item.tool_name,
                content=item.content,
                tool_call_id=item.tool_call_id,
                outcome="failed" if item.failed else "success",
                provider_name=self._provider_name,
            )
            ev = self.parts_manager.handle_part(
                vendor_part_id=f"native-ret:{item.tool_call_id}", part=part
            )
            return segment + 1, [ev]
        if isinstance(item, ToolCallEvent):
            events = list(
                self.parts_manager.handle_tool_call_delta_events(
                    vendor_part_id=item.tool_call_id,
                    tool_name=item.tool_name,
                    args=json.dumps(item.args, ensure_ascii=False),
                    tool_call_id=item.tool_call_id,
                )
            )
            return segment, events
        if isinstance(item, UsageEvent):
            self._usage += item.usage
        return segment, []

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        segment = 0
        while True:
            item = await self._session.next_event()
            if isinstance(item, StreamCancelled):
                return
            if isinstance(item, Exception):
                raise ModelAPIError(model_name=self._model_name, message=str(item)) from item
            if isinstance(item, StepBoundary):
                if self.cancelled:
                    return
                if item.error is not None:
                    raise ModelAPIError(model_name=self._model_name, message=item.error)
                self.step_complete = True
                self.finish_reason = item.finish_reason
                return
            segment, events = self._translate_item(item, segment)
            for event in events:
                yield event


class GoogleAIModel(BridgedAgentModel):
    """Pydantic AI Model backed by Google Antigravity over ACP (`google-ai:<model>`)."""

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Advertise Antigravity's native web search tool."""
        return frozenset({WebSearchTool})

    def __init__(
        self,
        model_name: str,
        *,
        provider: Literal["google-ai"] | GoogleAIProvider = "google-ai",
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ) -> None:
        resolved_provider = GoogleAIProvider() if provider == "google-ai" else provider
        session = AntigravityACPSession(model_name=model_name, provider=resolved_provider)
        super().__init__(
            model_name,
            provider=resolved_provider,
            session=session,
            profile=profile,
            settings=settings,
        )
        self._session_provider = resolved_provider
        self._acp_session = session

    async def __aenter__(self) -> Self:
        """Start the first session's slow steps now, since a prompt usually follows."""
        prewarm(self._session_provider)
        return await super().__aenter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> bool | None:
        try:
            await discard_warm(self._session_provider)
        finally:
            await super().__aexit__(exc_type, exc_val, exc_tb)
        return None

    def independent_session(self) -> GoogleAIModel:
        """Open a separate subprocess on demand with the same account and model options."""
        return GoogleAIModel(
            self.model_name,
            provider=self._session_provider,
            profile=self.profile,
            settings=self.settings,
        )

    def _build_streamed_response(
        self,
        model_request_parameters: ModelRequestParameters,
    ) -> StreamedResponse:
        response = _GoogleAIStreamedResponse(
            model_request_parameters=model_request_parameters,
            _model_name=self._model_name,
            _provider_name=self._provider.name,
            _provider_url=self._provider.base_url,
            _session=self._acp_session,
        )
        if (session_id := self._acp_session.acp_session_id) is not None:
            response.provider_details = {ACP_SESSION_ID_KEY: session_id}
        return response
