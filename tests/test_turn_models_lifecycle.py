"""Regression tests for cached override model async lifecycle in LocalRuntime."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from types import TracebackType
from typing import Self

import pytest
from ag_ui.core import EventType
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

from py_agent.config import PySettings
from py_agent.core.agent.providers import _WindowModel
from py_agent.core.session import LocalRuntime
from py_agent.plugins import PluginContext, PluginRegistry, ProviderExtension, PyPlugin
from py_agent.protocol import ModelCatalogEntry, RunRequest
from py_agent.providers.metadata import DiscoveredModel


class _TrackedModel(FunctionModel):
    """FunctionModel recording async entry, exit, and active state during turns."""

    def __init__(
        self,
        tag: str,
        *,
        on_enter: Callable[[], Awaitable[object] | None] | None = None,
        enter_error: Exception | None = None,
        exit_error: Exception | None = None,
    ) -> None:
        self.tag, self.enters, self.exits, self.active = tag, 0, 0, False
        self.seen_active: list[bool] = []
        self.exit_exc_types: list[type[BaseException] | None] = []
        self._on_enter, self._enter_error, self._exit_error = on_enter, enter_error, exit_error

        async def _stream(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
            self.seen_active.append(self.active)
            yield f"reply:{self.tag}"

        super().__init__(stream_function=_stream)

    async def __aenter__(self) -> Self:
        if self._on_enter is not None and (waiter := self._on_enter()) is not None:
            await waiter
        if self._enter_error is not None:
            raise self._enter_error
        self.enters += 1
        self.active = True
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.exits += 1
        self.active = False
        self.exit_exc_types.append(exc_type)
        if self._exit_error is not None:
            raise self._exit_error


class _TrackedProviderPlugin(PyPlugin):
    name = "tracked"

    def __init__(self, factory: Callable[[str, str | None], Model]) -> None:
        self._factory = factory

    def provider(self, ctx: PluginContext) -> ProviderExtension:
        _ = ctx

        async def models(_refresh) -> list[ModelCatalogEntry]:
            return [
                ModelCatalogEntry(spec="tracked:default", model_id="default", provider="tracked"),
                ModelCatalogEntry(spec="tracked:override", model_id="override", provider="tracked"),
            ]

        return ProviderExtension(prefix=self.name, resolve=self._factory, models=models)


def _settings(
    tmp_path: Path, *, model_overrides: dict[str, dict[str, int]] | None = None
) -> PySettings:
    return PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "sessions.db",
        model="tracked:default",
        cli_overrides={"model": "tracked:default"},
        model_overrides=model_overrides or {},
    )


async def _run_turn(
    runtime: LocalRuntime,
    *,
    thread_id: str = "t1",
    prompt: str = "hi",
    model_override: str | None = None,
    fast_mode: bool | None = None,
) -> None:
    req = RunRequest(
        thread_id=thread_id, prompt=prompt, model_override=model_override, fast_mode=fast_mode
    )
    events = [ev async for ev in runtime.run_stream(req)]
    assert events[-1].type == EventType.RUN_FINISHED


async def test_override_model_enters_once_across_turns_and_exits_once(tmp_path: Path) -> None:
    plugin = _TrackedProviderPlugin(lambda model_id, _p: _TrackedModel(model_id))
    async with LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin])) as runtime:
        for idx in range(4):
            await _run_turn(runtime, prompt=f"turn {idx}", model_override="tracked:override")
        override = runtime._override_models.cache["tracked:override", None, None]
        assert isinstance(override, _TrackedModel)
        assert (override.enters, override.exits) == (1, 0)
        assert override.seen_active == [True, True, True, True]
    assert (override.enters, override.exits) == (1, 1)
    assert override.exit_exc_types == [None]


async def test_reload_releases_old_overrides_once_and_reenters_after_reload(tmp_path: Path) -> None:
    plugin = _TrackedProviderPlugin(lambda model_id, _p: _TrackedModel(model_id))
    async with LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin])) as runtime:
        await _run_turn(runtime, prompt="before-1", model_override="tracked:override")
        await _run_turn(runtime, prompt="before-2", model_override="tracked:override")
        first = runtime._override_models.cache["tracked:override", None, None]
        assert isinstance(first, _TrackedModel)
        assert (first.enters, first.exits) == (1, 0)

        summary = await runtime.catalog.reload()
        assert summary.model == "tracked:default"
        assert (first.enters, first.exits) == (1, 1)

        await _run_turn(runtime, prompt="after-1", model_override="tracked:override")
        second = runtime._override_models.cache["tracked:override", None, None]
        assert isinstance(second, _TrackedModel)
        assert second is not first
        assert (second.enters, second.exits) == (1, 0)
        assert (first.enters, first.exits) == (1, 1)
    assert (first.enters, first.exits) == (1, 1)
    assert (second.enters, second.exits) == (1, 1)


async def test_concurrent_threads_enter_shared_override_once(tmp_path: Path) -> None:
    enter_started, allow_finish = asyncio.Event(), asyncio.Event()

    def _gate() -> Awaitable[object]:
        enter_started.set()
        return allow_finish.wait()

    plugin = _TrackedProviderPlugin(
        lambda model_id, _p: _TrackedModel(
            model_id, on_enter=_gate if model_id == "override" else None
        )
    )
    async with LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin])) as runtime:
        t1 = asyncio.create_task(
            _run_turn(runtime, thread_id="a", prompt="one", model_override="tracked:override")
        )
        await enter_started.wait()
        t2 = asyncio.create_task(
            _run_turn(runtime, thread_id="b", prompt="two", model_override="tracked:override")
        )
        await asyncio.sleep(0)
        allow_finish.set()
        await asyncio.gather(t1, t2)
        override = runtime._override_models.cache["tracked:override", None, None]
        assert isinstance(override, _TrackedModel)
        assert (override.enters, override.exits) == (1, 0)
        assert override.seen_active == [True, True]
    assert (override.enters, override.exits) == (1, 1)


async def test_failed_enter_evicts_cache_and_never_exits_unentered_model(tmp_path: Path) -> None:
    created: list[_TrackedModel] = []

    def _factory(model_id: str, _profile: str | None) -> _TrackedModel:
        if model_id != "override":
            return _TrackedModel(model_id)
        err = RuntimeError("handshake failed") if not created else None
        model = _TrackedModel(f"override-{len(created) + 1}", enter_error=err)
        created.append(model)
        return model

    plugin = _TrackedProviderPlugin(_factory)
    async with LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin])) as runtime:
        with pytest.raises(RuntimeError, match="handshake failed"):
            await _run_turn(runtime, prompt="fail", model_override="tracked:override")
        assert len(created) == 1
        assert (created[0].enters, created[0].exits) == (0, 0)
        assert not runtime._override_models.cache

        await _run_turn(runtime, prompt="recover", model_override="tracked:override")
        assert len(created) == 2
        assert (created[1].enters, created[1].exits) == (1, 0)
    assert (created[0].enters, created[0].exits) == (0, 0)
    assert (created[1].enters, created[1].exits) == (1, 1)


async def test_exit_and_reload_errors_still_release_all_entered_models(tmp_path: Path) -> None:
    models_by_id: dict[str, _TrackedModel] = {}

    def _factory(model_id: str, _profile: str | None) -> _TrackedModel:
        err = RuntimeError("close-b failed") if model_id == "b" else None
        model = _TrackedModel(model_id, exit_error=err)
        models_by_id[f"{model_id}:{len(models_by_id)}"] = model
        return model

    plugin = _TrackedProviderPlugin(_factory)
    runtime = LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin]))
    await runtime.__aenter__()
    await _run_turn(runtime, prompt="a1", model_override="tracked:a")
    await _run_turn(runtime, prompt="b1", model_override="tracked:b")
    with pytest.raises(RuntimeError, match="close-b failed"):
        await runtime.catalog.reload()
    assert all((m.enters, m.exits) == (1, 1) for m in models_by_id.values() if m.exits)
    assert len([m for m in models_by_id.values() if (m.enters, m.exits) == (1, 1)]) == 3

    await _run_turn(runtime, prompt="a2", model_override="tracked:a")
    await _run_turn(runtime, prompt="b2", model_override="tracked:b")
    with pytest.raises(RuntimeError, match="close-b failed"):
        await runtime.__aexit__(ValueError, ValueError("body"), None)
    assert all((m.enters, m.exits) == (1, 1) for m in models_by_id.values())


async def test_unentered_runtime_and_unused_resolve_never_produce_unmatched_exit(
    tmp_path: Path,
) -> None:
    plugin = _TrackedProviderPlugin(lambda model_id, _p: _TrackedModel(model_id))
    settings = _settings(tmp_path)
    runtime = LocalRuntime(settings, plugins=PluginRegistry([plugin]))
    await _run_turn(runtime, prompt="no-ctx-1", model_override="tracked:override")
    await _run_turn(runtime, prompt="no-ctx-2", model_override="tracked:override")
    cached = runtime._override_models.cache["tracked:override", None, None]
    assert isinstance(cached, _TrackedModel)
    assert (cached.enters, cached.exits) == (0, 0)
    await runtime.catalog.reload()
    assert (cached.enters, cached.exits) == (0, 0)

    async with LocalRuntime(settings, plugins=PluginRegistry([plugin])) as entered:
        resolved = entered._override_models.resolve("tracked:override", fast_mode=None)
        assert isinstance(resolved, _TrackedModel)
        assert (resolved.enters, resolved.exits) == (0, 0)
    assert (resolved.enters, resolved.exits) == (0, 0)


async def test_distinct_window_effort_fast_keys_and_manual_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = _TrackedProviderPlugin(lambda model_id, _p: _TrackedModel(model_id))
    settings = _settings(tmp_path, model_overrides={"tracked:override": {"context_window": 64000}})
    async with LocalRuntime(settings, plugins=PluginRegistry([plugin])) as runtime:
        await _run_turn(runtime, thread_id="c1", prompt="seed", model_override="tracked:override")
        w64 = runtime._override_models.cache["tracked:override", None, 64000]
        assert isinstance(w64, _WindowModel)
        assert isinstance(w64.wrapped, _TrackedModel)
        assert (w64.wrapped.enters, w64.wrapped.exits) == (1, 0)

        await runtime.compact_session("c1", model_override="tracked:override")
        assert (w64.wrapped.enters, w64.wrapped.exits) == (1, 0)

        await runtime.compact_session("c1", model_override="tracked:compact-only")
        compact_only = runtime._override_models.cache["tracked:compact-only", None, None]
        assert isinstance(compact_only, _TrackedModel)
        assert (compact_only.enters, compact_only.exits) == (1, 0)

        runtime._bindings.providers.metadata["tracked:override"] = DiscoveredModel(
            id="override", context_window=128000, fast_supported=True
        )
        runtime._settings.model_overrides.clear()
        await _run_turn(runtime, thread_id="c1", prompt="wide", model_override="tracked:override")
        w128 = runtime._override_models.cache["tracked:override", None, 128000]
        assert isinstance(w128, _WindowModel)
        assert isinstance(w128.wrapped, _TrackedModel)
        assert w128.wrapped is not w64.wrapped

        created_x: list[_TrackedModel] = []
        monkeypatch.setattr(
            runtime._bindings.providers,
            "resolve",
            lambda spec, *, fast_mode=None: (
                created_x.append(_TrackedModel(f"{spec}:{fast_mode}")) or created_x[-1]
            ),
        )
        runtime._bindings.providers.metadata["x:grok"] = DiscoveredModel(
            id="grok", efforts=("low", "high"), fast_supported=True
        )
        fast = await runtime._override_models.acquire("x:grok", fast_mode=True)
        slow = await runtime._override_models.acquire("x:grok", fast_mode=False)
        runtime._bindings.providers.metadata["x:grok"] = DiscoveredModel(
            id="grok", efforts=("low", "high", "max"), fast_supported=True
        )
        wider_effort = await runtime._override_models.acquire("x:grok", fast_mode=False)
        assert len({id(fast), id(slow), id(wider_effort)}) == 3
        assert all((m.enters, m.exits) == (1, 0) for m in created_x)

    assert (w64.wrapped.enters, w64.wrapped.exits) == (1, 1)
    assert (compact_only.enters, compact_only.exits) == (1, 1)
    assert (w128.wrapped.enters, w128.wrapped.exits) == (1, 1)
    assert all((m.enters, m.exits) == (1, 1) for m in created_x)


async def test_openai_responses_override_owns_its_client_until_reload_or_exit(
    tmp_path: Path,
) -> None:
    def _factory(model_id: str, _profile: str | None) -> Model:
        if model_id == "ws-override":
            return OpenAIResponsesModel(model_id, provider=OpenAIProvider(api_key="test-key"))
        return _TrackedModel(model_id)

    plugin = _TrackedProviderPlugin(_factory)
    async with LocalRuntime(_settings(tmp_path), plugins=PluginRegistry([plugin])) as runtime:
        first = await runtime._override_models.acquire("tracked:ws-override", fast_mode=None)
        second = await runtime._override_models.acquire("tracked:ws-override", fast_mode=None)
        assert isinstance(first, OpenAIResponsesModel)
        assert second is first
        assert first.provider is not None
        client = first.provider.client
        assert not client.is_closed()

        await runtime.catalog.reload()
        assert client.is_closed()
        reloaded = await runtime._override_models.acquire("tracked:ws-override", fast_mode=None)
        assert isinstance(reloaded, OpenAIResponsesModel)
        assert reloaded.provider is not None
        new_client = reloaded.provider.client
        assert new_client is not client
        assert not new_client.is_closed()

    assert new_client.is_closed()
