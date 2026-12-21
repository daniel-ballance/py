"""Shared Pydantic AI Model and StreamedResponse bases for bridged subscription providers."""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import Protocol

from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    check_allow_model_requests,
)
from pydantic_ai.native_tools import AbstractNativeTool
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.providers import Provider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext

from py_agent._shims.pydantic_ai_slim.parts_manager import PartsStreamedResponse
from py_agent._shims.pydantic_ai_slim.private import AnyRunContext
from py_agent.providers._common import extract_instructions


class BridgedSessionProtocol(Protocol):
    """Minimal stateful subprocess session contract required by BridgedAgentModel."""

    @property
    def prompt_pending(self) -> bool: ...
    async def reset(self) -> None: ...
    async def cancel_stream(self) -> None: ...
    async def abandon_step(self) -> None: ...
    async def start_or_resume_step(
        self,
        *,
        messages: Sequence[ModelMessage],
        instructions: str,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> None: ...


@dataclass(kw_only=True)
class BridgedStreamedResponse(PartsStreamedResponse):
    """Shared StreamedResponse metadata and cancel hook for bridged subscription providers."""

    _model_name: str
    _provider_name: str
    _provider_url: str
    _timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    step_complete: bool = field(default=False, init=False)

    @property
    def model_name(self) -> str:
        """Return active model slug."""
        return self._model_name

    @property
    def provider_name(self) -> str:
        """Return provider prefix."""
        return self._provider_name

    @property
    def provider_url(self) -> str:
        """Return virtual provider URL."""
        return self._provider_url

    @property
    def timestamp(self) -> datetime:
        """Return UTC response timestamp."""
        return self._timestamp


class BridgedAgentModel(Model):
    """Base pydantic_ai.models.Model for stateful bridged subscription providers."""

    def __init__(
        self,
        model_name: str,
        *,
        provider: Provider[None],
        session: BridgedSessionProtocol,
        profile: ModelProfileSpec | None = None,
        settings: ModelSettings | None = None,
    ) -> None:
        self._model_name = model_name
        self._provider: Provider[None] = provider
        super().__init__(
            settings=settings,
            profile=profile or self._provider.model_profile(model_name),
        )
        self._session = session
        self._step_lock = asyncio.Lock()
        self._prompt_owner: asyncio.Task[object] | None = None
        self._prompt_run_id: str | None = None

    @property
    def model_name(self) -> str:
        """Return the active subscription model slug."""
        return self._model_name

    @property
    def system(self) -> str:
        """Return the subscription provider prefix distinct from metered API providers."""
        return self._provider.name

    @property
    def base_url(self) -> str | None:
        """Return the virtual base URL identifying this bridged provider."""
        return self._provider.base_url

    def unsupported_native_tool_settings(self, native_tool: AbstractNativeTool) -> frozenset[str]:
        """Agentic CLI harnesses cannot enforce Pydantic AI native-tool restricting settings."""
        return native_tool.restricting_settings

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_val: BaseException | None = None,
        exc_tb: TracebackType | None = None,
    ) -> bool | None:
        """Shut down the underlying bridged session and FastMCP server cleanly."""
        async with self._step_lock:
            try:
                await self._session.reset()
            finally:
                self._prompt_owner = None
                self._prompt_run_id = None
                await super().__aexit__(exc_type, exc_val, exc_tb)
        return None

    def _build_streamed_response(
        self,
        model_request_parameters: ModelRequestParameters,
    ) -> StreamedResponse:
        raise NotImplementedError

    def _stamp_response_metadata(self, response: StreamedResponse) -> None:
        response.canonical_system = self._canonical_system_stamp
        response.pricing_provider = self._pricing_provider_stamp

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Execute one non-streaming step by draining request_stream."""
        async with self.request_stream(
            messages, model_settings, model_request_parameters
        ) as stream:
            async for _ in stream:
                pass
            return stream.get()

    def _assert_not_owned_by_other_run(
        self,
        owner: asyncio.Task[object] | None,
        run_id: str | None,
    ) -> None:
        previous = self._prompt_owner
        same_run = run_id is not None and run_id == self._prompt_run_id
        if (
            self._session.prompt_pending
            and previous is not None
            and previous is not owner
            and not previous.done()
            and not same_run
        ):
            msg = f"Provider `{self._provider.name}` is waiting for tools from another run."
            raise UserError(msg)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[AnyRunContext] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        """Run one streaming step, interrupting rather than discarding the backend on abort."""
        check_allow_model_requests()
        owner = asyncio.current_task()
        run_id = (
            run_context.run_id
            if run_context is not None
            else (messages[-1].run_id if len(messages) > 0 else None)
        )
        async with self._step_lock:
            self._assert_not_owned_by_other_run(owner, run_id)
            prepared_settings, prepared_params = self.prepare_request(
                model_settings, model_request_parameters
            )
            if prepared_params.thinking is not None:
                merged: dict[str, object] = dict(prepared_settings or {})
                merged["thinking"] = prepared_params.thinking
                prepared_settings = ModelSettings(**merged)
            instructions = extract_instructions(
                messages, self._get_instruction_parts(messages, prepared_params)
            )
            try:
                await self._session.start_or_resume_step(
                    messages=messages,
                    instructions=instructions,
                    model_settings=prepared_settings,
                    model_request_parameters=prepared_params,
                )
                response = self._build_streamed_response(prepared_params)
                self._stamp_response_metadata(response)
                completed = False
                try:
                    yield response
                    completed = (
                        bool(getattr(response, "step_complete", False)) and not response.cancelled
                    )
                finally:
                    if not completed:
                        await self._session.abandon_step()
            finally:
                pending = self._session.prompt_pending
                self._prompt_owner = owner if pending else None
                self._prompt_run_id = run_id if pending else None
