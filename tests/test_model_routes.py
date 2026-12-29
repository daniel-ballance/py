"""Every route from Py to a model must run the request hooks that plugins contribute."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from ag_ui.core import EventType
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapModelRequestHandler
from pydantic_ai.messages import (
    CompactionPart,
    ModelMessage,
    ModelRequestPart,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ToolCallPart,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile

from py_agent.config import PySettings
from py_agent.core.agent import context
from py_agent.core.session import LocalRuntime, create_step_store
from py_agent.plugins import PluginContext, PyPlugin
from py_agent.plugins.builtin import resolve_registry
from py_agent.protocol import RunRequest

SECRET = "SECRET-123"
type Step = str | DeltaToolCalls


def _redact_part(item: ModelRequestPart | ModelResponsePart) -> Any:
    """Clean every part except summaries, which must already be clean when Py writes them."""
    if isinstance(item, ToolCallPart):
        return replace(item, args=str(item.args).replace(SECRET, "[redacted]"))
    text = getattr(item, "content", None)
    if isinstance(item, CompactionPart) or not isinstance(text, str):
        return item
    return replace(item, content=text.replace(SECRET, "[redacted]"))


def _redact(messages: list[ModelMessage]) -> list[ModelMessage]:
    return [
        replace(message, parts=[_redact_part(part) for part in message.parts])
        if SECRET in str(message)
        else message
        for message in messages
    ]


class _Redact(AbstractCapability[None]):
    def __init__(self, hook: str) -> None:
        self.hook = hook

    def _edit(self, hook: str, request: ModelRequestContext) -> ModelRequestContext:
        if hook != self.hook:
            return request
        return replace(request, messages=_redact(request.messages))

    async def process_history(
        self, ctx: RunContext[None], messages: list[ModelMessage]
    ) -> list[ModelMessage]:
        _ = ctx
        return _redact(messages) if self.hook == "process_history" else messages

    async def before_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        _ = ctx
        return self._edit("before_model_request", request_context)

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        _ = ctx
        return self._edit("prepare_model_request", request_context)

    async def wrap_model_request(
        self,
        ctx: RunContext[None],
        *,
        request_context: ModelRequestContext,
        handler: WrapModelRequestHandler,
    ) -> ModelResponse:
        _ = ctx
        return await handler(self._edit("wrap_model_request", request_context))


class _RedactPlugin(PyPlugin):
    name = "redact"

    def __init__(self, hook: str) -> None:
        self.hook = hook

    def agent_capability(self, ctx: PluginContext) -> AbstractCapability[None]:
        _ = ctx
        return _Redact(self.hook)


class _Recorder(FunctionModel):
    """Keep everything the provider would receive, tagged with how it was sent."""

    def __init__(self, *, native: bool) -> None:
        super().__init__(
            self._reply,
            stream_function=self._stream,
            profile=ModelProfile(
                context_window=1000,
                supports_compaction_on_demand=native,
                compaction_instructions="replaces_prompt",
            ),
        )
        self.script: list[Step] = []
        self.sent: list[tuple[str, str]] = []
        self.compacted = asyncio.Event()

    def _reply(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _ = info
        self.sent.append(("summary", str(messages)))
        return ModelResponse(parts=[TextPart("reply")])

    async def _stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Step]:
        _ = info
        self.sent.append(("stream", str(messages)))
        yield self.script.pop(0) if self.script else "reply"

    async def compact_messages(
        self, request_context: ModelRequestContext, *, instructions: str | None = None
    ) -> ModelResponse:
        _ = instructions
        self.sent.append(("compact", str(request_context.messages)))
        self.compacted.set()
        return ModelResponse(
            parts=[CompactionPart(provider_name=self.system, encrypted_content="prepared")],
            provider_name=self.system,
        )


async def _turn(runtime: LocalRuntime, prompt: str) -> None:
    async with asyncio.timeout(5):
        events = [e async for e in runtime.run_stream(RunRequest(thread_id="chat", prompt=prompt))]
    assert events[-1].type == EventType.RUN_FINISHED, events[-1]


class _Usage:
    level = 100

    def __call__(self, *_args: object, **_kwargs: object) -> int:
        return self.level


# Add a row here for any new code that sends messages to a model.
type Route = Callable[[LocalRuntime, _Recorder, _Usage], Awaitable[None]]


async def _plain_turn(runtime: LocalRuntime, model: _Recorder, usage: _Usage) -> None:
    await _turn(runtime, f"my key is {SECRET}")


async def _inline_compaction(runtime: LocalRuntime, model: _Recorder, usage: _Usage) -> None:
    await _turn(runtime, f"my key is {SECRET}")
    usage.level = 950
    await _turn(runtime, "go on")


async def _background_compaction(runtime: LocalRuntime, model: _Recorder, usage: _Usage) -> None:
    usage.level = 800
    await _turn(runtime, f"my key is {SECRET}")
    async with asyncio.timeout(3):
        await model.compacted.wait()


async def _manual_compaction(runtime: LocalRuntime, model: _Recorder, usage: _Usage) -> None:
    await _turn(runtime, f"my key is {SECRET}")
    for _ in range(4):
        await _turn(runtime, "word " * 400)
    summary = await runtime.compact_session("chat")
    assert summary.compacted, summary


def _delegate(agent: str) -> Route:
    async def route(runtime: LocalRuntime, model: _Recorder, usage: _Usage) -> None:
        args = json.dumps({"agent_name": agent, "task": f"use {SECRET}"})
        model.script = [
            {0: DeltaToolCall(name="load_capability", json_args='{"id": "sub_agents"}')},
            {0: DeltaToolCall(name="delegate_task", json_args=args)},
        ]
        await _turn(runtime, "delegate it")

    return route


ROUTES: dict[str, tuple[Route, str, tuple[str, ...]]] = {
    "turn": (_plain_turn, "stream", ()),
    "inline compaction": (_inline_compaction, "compact", ()),
    "background compaction": (_background_compaction, "compact", ("background_compaction",)),
    "manual compaction": (_manual_compaction, "compact", ()),
    "manual summary": (_manual_compaction, "summary", ()),
    "subagent self": (_delegate("self"), "stream", ("subagents",)),
    "subagent specialist": (_delegate("reviewer"), "stream", ("subagents",)),
}


@pytest.mark.parametrize(
    "hook",
    ["process_history", "before_model_request", "prepare_model_request", "wrap_model_request"],
)
@pytest.mark.parametrize("name", ROUTES)
async def test_every_model_route_runs_plugin_request_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, hook: str
) -> None:
    route, kind, plugins = ROUTES[name]
    agents = tmp_path / ".py" / "agents"
    agents.mkdir(parents=True)
    (agents / "reviewer.yaml").write_text("name: reviewer\ninstructions: Review.\n")
    usage = _Usage()
    monkeypatch.setattr(context, "estimate_context_tokens", usage)
    settings = PySettings(project_trusted=True, workspace=tmp_path, enabled_plugins=plugins)
    registry = resolve_registry(settings, None)
    registry.register(_RedactPlugin(hook))
    model = _Recorder(native=kind != "summary")
    async with LocalRuntime(
        settings, model=model, step_store=create_step_store(settings), plugins=registry
    ) as runtime:
        await route(runtime, model, usage)
        usage.level = 100
        await _turn(runtime, "and then?")
    assert any("[redacted]" in text for sent, text in model.sent if sent == kind)
    assert not [sent for sent, text in model.sent if SECRET in text]
