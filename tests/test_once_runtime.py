"""Core LocalRuntime and TurnModels tests for one-prompt model and reasoning overrides."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import pytest
from acp.experimental.v2.schema import TextContentBlock
from ag_ui.core import ActivitySnapshotEvent, BaseEvent, EventType
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile

from py_agent.config import PySettings
from py_agent.core.agent.providers import _WindowModel
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.acp.config import Controls
from py_agent.interfaces.acp.content import make_request
from py_agent.plugins import PluginContext, PluginRegistry, ProviderExtension, PyPlugin
from py_agent.protocol import (
    ACTIVITY_CONTEXT_USAGE,
    ConcurrentRunError,
    ModelCatalogEntry,
    RunRequest,
)


@dataclass(slots=True)
class _ObservedCall:
    tag: str
    thinking: object
    thinking_summary: object


class _ProbeModel(FunctionModel):
    def __init__(
        self,
        tag: str,
        calls: list[_ObservedCall],
        *,
        tool_call: bool = False,
        gate: asyncio.Event | None = None,
        started: asyncio.Event | None = None,
    ) -> None:
        self.tag, self.enters, self.exits, self._step = tag, 0, 0, 0

        async def _stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | DeltaToolCalls]:
            calls.append(
                _ObservedCall(
                    tag=tag,
                    thinking=info.model_request_parameters.thinking,
                    thinking_summary=(info.model_settings or {}).get("thinking_summary"),
                )
            )
            if started is not None:
                started.set()
            if gate is not None:
                await gate.wait()
            self._step += 1
            if tool_call and self._step == 1 and len(messages) == 1:
                yield {0: DeltaToolCall(name="run_code", json_args='{"code": "\'x\' * 400"}')}
                return
            yield f"reply:{tag}:{self._step}"

        def _req(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart(f"summary:{tag}")])

        super().__init__(
            _req, stream_function=_stream, profile=ModelProfile(supports_thinking=True)
        )

    async def __aenter__(self) -> Self:
        self.enters += 1
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.exits += 1


class _ProbePlugin(PyPlugin):
    name = "probe"

    def __init__(
        self,
        calls: list[_ObservedCall],
        *,
        tool_models: set[str] | None = None,
        gate: asyncio.Event | None = None,
        started: asyncio.Event | None = None,
    ) -> None:
        self.calls, self.created = calls, []
        self._tool_models, self._gate, self._started = tool_models or set(), gate, started

    def provider(self, ctx: PluginContext) -> ProviderExtension:
        _ = ctx

        def resolve(model_id: str, _profile: str | None) -> Model:
            model = _ProbeModel(
                model_id,
                self.calls,
                tool_call=model_id in self._tool_models,
                gate=self._gate if model_id == "review" else None,
                started=self._started if model_id == "review" else None,
            )
            self.created.append(model)
            return model

        async def models(_refresh) -> list[ModelCatalogEntry]:
            return [
                ModelCatalogEntry(
                    spec="probe:daily",
                    model_id="daily",
                    provider="probe",
                    reasoning_levels=["low", "medium"],
                    context_window=64000,
                    max_context_window=128000,
                ),
                ModelCatalogEntry(
                    spec="probe:review",
                    model_id="review",
                    provider="probe",
                    reasoning_levels=["low", "high"],
                    context_window=128000,
                    max_context_window=256000,
                ),
                ModelCatalogEntry(
                    spec="probe:plain",
                    model_id="plain",
                    provider="probe",
                    reasoning_levels=[],
                    context_window=32000,
                ),
                ModelCatalogEntry(
                    spec="probe:offline",
                    model_id="offline",
                    provider="probe",
                    available=False,
                    reasoning_levels=["low"],
                    context_window=32000,
                ),
                ModelCatalogEntry(
                    spec="probe:unbounded",
                    model_id="unbounded",
                    provider="probe",
                    reasoning_levels=["low"],
                ),
                ModelCatalogEntry(
                    spec="probe:fast",
                    model_id="fast",
                    provider="probe",
                    reasoning_levels=["low"],
                    context_window=64000,
                    fast_supported=True,
                ),
            ]

        return ProviderExtension(prefix="probe", resolve=resolve, models=models)


def _settings(tmp_path: Path, model: str = "probe:daily") -> PySettings:
    return PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "sessions.db",
        model=model,
        reasoning_effort="medium",
    )


async def _run(runtime: LocalRuntime, request: RunRequest) -> list[BaseEvent]:
    return [ev async for ev in runtime.run_stream(request)]


def _windows(events: list[BaseEvent]) -> list[int]:
    return [
        win
        for ev in events
        if isinstance(ev, ActivitySnapshotEvent)
        and ev.activity_type == ACTIVITY_CONTEXT_USAGE
        and isinstance(win := ev.content.get("windowTokens"), int)
    ]


async def test_multistep_tool_turn_keeps_override_then_reverts(tmp_path: Path) -> None:
    calls: list[_ObservedCall] = []
    settings = _settings(tmp_path)
    async with LocalRuntime(
        settings, plugins=PluginRegistry([_ProbePlugin(calls, tool_models={"review"})])
    ) as runtime:
        await runtime.catalog.list_models()
        once_events = await _run(
            runtime,
            RunRequest(
                thread_id="t1",
                prompt="run tool",
                model_override="probe:review",
                reasoning_effort="high",
                context_window=96000,
            ),
        )
        assert once_events[-1].type == EventType.RUN_FINISHED
        assert len(calls) == 2
        assert all(
            c.tag == "review" and c.thinking == "high" and c.thinking_summary is True for c in calls
        )
        assert _windows(once_events)[-1] == 96000

        calls.clear()
        next_events = await _run(runtime, RunRequest(thread_id="t1", prompt="follow up"))
        assert next_events[-1].type == EventType.RUN_FINISHED
        assert len(calls) == 1
        assert calls[0].tag == "daily"
        assert calls[0].thinking == "medium"
        assert not settings.model_overrides
        assert not runtime._bindings.providers.metadata


async def test_reasoning_only_and_validation_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[_ObservedCall] = []
    async with LocalRuntime(
        _settings(tmp_path), plugins=PluginRegistry([_ProbePlugin(calls)])
    ) as runtime:
        await runtime.catalog.list_models()
        ev = await _run(runtime, RunRequest(thread_id="t1", prompt="low", reasoning_effort="low"))
        assert ev[-1].type == EventType.RUN_FINISHED
        assert (calls[-1].tag, calls[-1].thinking) == ("daily", "low")

        plain = await _run(
            runtime,
            RunRequest(
                thread_id="t1", prompt="off", model_override="probe:plain", reasoning_effort=False
            ),
        )
        assert plain[-1].type == EventType.RUN_FINISHED
        assert (calls[-1].tag, calls[-1].thinking) == ("plain", False)

        with pytest.raises(ValueError, match="Supported: low, medium"):
            await _run(runtime, RunRequest(thread_id="t1", prompt="bad", reasoning_effort="xhigh"))
        with pytest.raises(ValueError, match="does not support reasoning effort 'low'"):
            await _run(
                runtime,
                RunRequest(
                    thread_id="t1",
                    prompt="bad",
                    model_override="probe:plain",
                    reasoning_effort="low",
                ),
            )
        with pytest.raises(ValueError, match="is not available"):
            await _run(
                runtime, RunRequest(thread_id="t1", prompt="off", model_override="probe:offline")
            )

        providers = runtime._bindings.providers
        assert providers.profile_context_window("unknown:model") is None
        assert providers.profile_context_window("openai:gpt-5") is None
        monkeypatch.setattr(
            "py_agent.core.agent.providers.resolve_model_profile",
            lambda _spec: {"context_window": 48000},
        )
        assert providers.profile_context_window("probe:unbounded") == 48000


async def test_context_window_speed_and_injected_default_validation(tmp_path: Path) -> None:
    calls: list[_ObservedCall] = []
    async with LocalRuntime(
        _settings(tmp_path), plugins=PluginRegistry([_ProbePlugin(calls)])
    ) as runtime:
        await runtime.catalog.list_models()
        ev_max = await _run(
            runtime,
            RunRequest(
                thread_id="t1", prompt="max", model_override="probe:review", context_window=256000
            ),
        )
        assert ev_max[-1].type == EventType.RUN_FINISHED
        ev_def = await _run(runtime, RunRequest(thread_id="t1", prompt="def", context_window=48000))
        assert ev_def[-1].type == EventType.RUN_FINISHED

        for req, match in [
            (
                RunRequest(
                    thread_id="t1",
                    prompt="big",
                    model_override="probe:review",
                    context_window=256001,
                ),
                "exceeds maximum 256000",
            ),
            (
                RunRequest(
                    thread_id="t1",
                    prompt="unb",
                    model_override="probe:unbounded",
                    context_window=32000,
                ),
                "no known context window limit",
            ),
            (
                RunRequest(
                    thread_id="t1", prompt="fast", model_override="probe:review", fast_mode=True
                ),
                "Fast mode is not advertised",
            ),
            (
                RunRequest(
                    thread_id="t1", prompt="fast", model_override="probe:fast", fast_mode=True
                ),
                "does not support speed selection",
            ),
        ]:
            with pytest.raises(ValueError, match=match):
                await _run(runtime, req)

    async def _stream(_msgs: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
        yield "injected"

    injected = FunctionModel(stream_function=_stream, profile=ModelProfile(context_window=40000))
    async with LocalRuntime(_settings(tmp_path), model=injected) as rt_inj:
        ok = await _run(rt_inj, RunRequest(thread_id="ti", prompt="same", context_window=40000))
        assert ok[-1].type == EventType.RUN_FINISHED
        with pytest.raises(ValueError, match="injected default model"):
            await _run(rt_inj, RunRequest(thread_id="ti", prompt="diff", context_window=32000))


async def test_window_cache_isolation_lifecycle_and_compaction_non_leak(tmp_path: Path) -> None:
    calls: list[_ObservedCall] = []
    plugin = _ProbePlugin(calls, tool_models={"review"})
    async with LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin])) as runtime:
        await runtime.catalog.list_models()
        for win in (64000, 96000, 64000, None):
            ev = await _run(
                runtime,
                RunRequest(
                    thread_id="t-cache",
                    prompt=f"w={win}",
                    model_override="probe:review",
                    context_window=win,
                ),
            )
            assert ev[-1].type == EventType.RUN_FINISHED
        m64 = runtime._override_models.cache["probe:review", None, 64000]
        m96 = runtime._override_models.cache["probe:review", None, 96000]
        m_none = runtime._override_models.cache["probe:review", None, None]
        assert isinstance(m64, _WindowModel)
        assert isinstance(m96, _WindowModel)
        assert m64 is not m96
        assert (m64.profile["context_window"], m96.profile["context_window"]) == (64000, 96000)
        assert isinstance(m_none, _ProbeModel)
        assert all(m.enters == 1 and m.exits == 0 for m in plugin.created if m.tag == "review")

        summary = await runtime.compact_session("t-cache", keep_recent_messages=0)
        assert summary.compacted is True
        assert ("probe:review", None, 64000) in runtime._override_models.cache
        assert ("probe:review", None, 96000) in runtime._override_models.cache
        assert not runtime._settings.model_overrides
    assert all(m.enters == 1 and m.exits == 1 for m in plugin.created if m.tag == "review")


async def test_rejection_cancel_non_leak_parallel_threads_and_acp(tmp_path: Path) -> None:
    calls: list[_ObservedCall] = []
    gate, started = asyncio.Event(), asyncio.Event()
    plugin = _ProbePlugin(calls, gate=gate, started=started)
    async with LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin])) as runtime:
        models = await runtime.catalog.list_models()
        with pytest.raises(ValueError, match="exceeds maximum"):
            await _run(runtime, RunRequest(thread_id="t-rej", prompt="bad", context_window=999999))
        assert "t-rej" not in runtime._turns
        assert (await _run(runtime, RunRequest(thread_id="t-rej", prompt="ok")))[
            -1
        ].type == EventType.RUN_FINISHED

        cancel_task = asyncio.create_task(
            _run(
                runtime,
                RunRequest(
                    thread_id="t-can",
                    prompt="slow",
                    model_override="probe:review",
                    reasoning_effort="high",
                ),
            )
        )
        await started.wait()
        with pytest.raises(ConcurrentRunError):
            await _run(runtime, RunRequest(thread_id="t-can", prompt="dup"))
        assert runtime.cancel("t-can") is True
        gate.set()
        await cancel_task

        calls.clear()
        assert (await _run(runtime, RunRequest(thread_id="t-can", prompt="next")))[
            -1
        ].type == EventType.RUN_FINISHED
        assert calls[-1].tag == "daily"

        calls.clear()
        res_a, res_b = await asyncio.gather(
            _run(
                runtime,
                RunRequest(
                    thread_id="t-a",
                    prompt="a",
                    model_override="probe:review",
                    reasoning_effort="high",
                ),
            ),
            _run(
                runtime,
                RunRequest(
                    thread_id="t-b",
                    prompt="b",
                    model_override="probe:daily",
                    reasoning_effort="low",
                ),
            ),
        )
        assert res_a[-1].type == EventType.RUN_FINISHED
        assert res_b[-1].type == EventType.RUN_FINISHED
        assert {(c.tag, c.thinking) for c in calls} == {("review", "high"), ("daily", "low")}

        info = runtime.session_info("t-acp")
        controls = Controls.from_rows(info, models, None)
        controls.set_value("model", "probe:review")
        controls.set_value("reasoning", "high")
        acp_req = make_request(
            controls, [TextContentBlock(type="text", text="acp")], message_id="m-1"
        )
        assert (await _run(runtime, acp_req))[-1].type == EventType.RUN_FINISHED
        assert (calls[-1].tag, calls[-1].thinking) == ("review", "high")
