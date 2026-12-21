"""Pydantic AI Model driving stripped-down Claude Code via Claude Agent SDK + FastMCP."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Literal

from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import ModelResponse, ModelResponseStreamEvent
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.native_tools import AbstractNativeTool, WebFetchTool, WebSearchTool
from pydantic_ai.profiles import ModelProfileSpec, merge_profile
from pydantic_ai.settings import ModelSettings
lazy from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    StreamEvent,
    UserMessage,
)

from py_agent._shims.pydantic_ai_slim.private import Hasher, response_digest
from py_agent.providers._bridged_model import BridgedAgentModel, BridgedStreamedResponse
from py_agent.providers.catalog import CLAUDE_DEFAULT_MODELS
from py_agent.providers.claude.continuity import (
    MESSAGE_UUID_KEY,
    RESUMED_FROM_KEY,
    SESSION_ID_KEY,
    continuation_id,
    resume_ids,
)
from py_agent.providers.claude.events import (
    FallbackContext,
    emit_assistant_fallback_parts,
    emit_content_block_delta,
    emit_content_block_start,
    emit_native_tool_returns,
)
from py_agent.providers.claude.provider import ClaudeProvider
from py_agent.providers.claude.session import ClaudeSession
from py_agent.providers.claude.settings import (
    ClaudeUsageTracker,
    StepBoundary,
    StreamCancelled,
    usage_from_dict,
)

DEFAULT_MODELS: tuple[str, ...] = CLAUDE_DEFAULT_MODELS


@dataclass(slots=True)
class _StreamState:
    saw_stream_deltas: bool = False
    step_idx: int = 0
    native_indices: set[tuple[int, int]] = field(default_factory=set)
    usage_tracker: ClaudeUsageTracker = field(default_factory=ClaudeUsageTracker)


@dataclass(kw_only=True)
class _ClaudeStreamedResponse(BridgedStreamedResponse):
    """Streams Anthropic SSE events from ClaudeSDKClient into Pydantic AI parts.

    `_history` digests the messages the response is created from, so a later process can resume.
    """

    _session: ClaudeSession
    _history: Hasher | None = None

    async def close_stream(self) -> None:
        await self._session.cancel_stream()

    def _remember_position(self, session_id: str | None, message_uuid: str | None) -> None:
        details = dict(self.provider_details or {})
        if session_id is not None:
            details[SESSION_ID_KEY] = session_id
        if message_uuid is not None:
            details[MESSAGE_UUID_KEY] = message_uuid
        resumed_from = self._session.resumed_from
        if resumed_from is not None:
            details[RESUMED_FROM_KEY] = resumed_from
        self.provider_details = details

    def get(self) -> ModelResponse:
        """Return the response, digested when it ends a completed Claude Code step."""
        response = super().get()
        ids = resume_ids(response.provider_details)
        if self._history is None or ids is None or self.cancelled or not self.step_complete:
            return response
        digest = response_digest(self._history, response, continuation_id(*ids))
        return replace(response, history_digest=digest)

    def _finish_boundary(self, item: StepBoundary) -> None:
        if self.cancelled:
            return
        if item.error is not None:
            if item.api_error_status is not None:
                raise ModelHTTPError(
                    status_code=item.api_error_status,
                    model_name=self._model_name,
                    body=item.error,
                )
            raise ModelAPIError(model_name=self._model_name, message=item.error)
        self.step_complete = True
        self.finish_reason = item.finish_reason

    def _handle_stream_event(
        self,
        item: StreamEvent,
        state: _StreamState,
    ) -> list[ModelResponseStreamEvent]:
        ev = item.event
        ev_type = ev.get("type")
        if ev_type == "message_start":
            state.step_idx += 1
            msg_obj = ev.get("message") or {}
            if isinstance(msg_obj, dict):
                if msg_obj.get("id"):
                    self.provider_response_id = str(msg_obj["id"])
                self._usage = state.usage_tracker.update(state.step_idx, msg_obj.get("usage"))
            return []
        if ev_type == "content_block_start":
            emitted, events = emit_content_block_start(
                parts_manager=self.parts_manager,
                strip_prefix=self._session.bridge.strip_prefix,
                step_idx=state.step_idx,
                ev=ev,
                native_block_indices=state.native_indices,
            )
            state.saw_stream_deltas = state.saw_stream_deltas or emitted
            return events
        if ev_type == "content_block_delta":
            emitted, events = emit_content_block_delta(
                parts_manager=self.parts_manager,
                step_idx=state.step_idx,
                ev=ev,
                native_block_indices=state.native_indices,
            )
            state.saw_stream_deltas = state.saw_stream_deltas or emitted
            return events
        if ev_type == "message_delta":
            self._usage = state.usage_tracker.update(state.step_idx, ev.get("usage"))
        return []

    def _translate_item(
        self,
        item: object,
        state: _StreamState,
    ) -> list[ModelResponseStreamEvent]:
        if isinstance(item, StreamEvent):
            return self._handle_stream_event(item, state)
        if isinstance(item, AssistantMessage):
            if item.message_id is not None and len(item.message_id) > 0:
                self.provider_response_id = item.message_id
            if item.parent_tool_use_id is None:
                self._remember_position(item.session_id, item.uuid)
            ctx = FallbackContext(
                parts_manager=self.parts_manager,
                strip_prefix=self._session.bridge.strip_prefix,
                provider_name=self._provider_name,
                step_idx=state.step_idx,
                saw_stream_deltas=state.saw_stream_deltas,
                native_call_ids=self._session.native_call_ids,
            )
            return list(emit_assistant_fallback_parts(ctx, item.content))
        if isinstance(item, UserMessage):
            if item.parent_tool_use_id is None:
                self._remember_position(None, item.uuid)
            return list(
                emit_native_tool_returns(
                    parts_manager=self.parts_manager,
                    provider_name=self._provider_name,
                    content=item.content,
                    native_call_ids=self._session.native_call_ids,
                )
            )
        if (
            isinstance(item, ResultMessage)
            and not state.usage_tracker.has_data
            and item.usage is not None
            and len(item.usage) > 0
        ):
            self._usage = usage_from_dict(item.usage)
        return []

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        state = _StreamState()
        while True:
            item = await self._session.next_event()
            if isinstance(item, StreamCancelled):
                return
            if isinstance(item, Exception):
                raise ModelAPIError(model_name=self._model_name, message=str(item)) from item
            if isinstance(item, StepBoundary):
                self._finish_boundary(item)
                return
            for event in self._translate_item(item, state):
                yield event


class ClaudeModel(BridgedAgentModel):
    """Pydantic AI Model backed by a stripped-down Claude Code session (`claude:<model>`)."""

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Advertise native web tools supported inside Claude Code."""
        return frozenset({WebSearchTool, WebFetchTool})

    def __init__(
        self,
        model_name: str,
        *,
        provider: Literal["claude"] | ClaudeProvider = "claude",
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ) -> None:
        resolved_provider = ClaudeProvider() if provider == "claude" else provider
        session_profile = resolved_provider.model_profile(model_name)
        if profile is not None and not callable(profile):
            session_profile = merge_profile(session_profile, profile)
        session = ClaudeSession(
            model_name=model_name, provider=resolved_provider, profile=session_profile
        )
        super().__init__(
            model_name,
            provider=resolved_provider,
            session=session,
            profile=profile,
            settings=settings,
        )
        self._session_provider = resolved_provider
        self._claude_session = session

    def independent_session(self) -> ClaudeModel:
        """Open a separate subprocess on demand with the same account and model options."""
        return ClaudeModel(
            self.model_name,
            provider=self._session_provider,
            profile=self.profile,
            settings=self.settings,
        )

    def _build_streamed_response(
        self,
        model_request_parameters: ModelRequestParameters,
    ) -> StreamedResponse:
        return _ClaudeStreamedResponse(
            model_request_parameters=model_request_parameters,
            _model_name=self._model_name,
            _provider_name=self._provider.name,
            _provider_url=self._provider.base_url,
            _session=self._claude_session,
            _history=self._claude_session.step_history,
        )
