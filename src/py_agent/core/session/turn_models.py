"""Resolve turn and manual compaction overrides without sharing premium and standard clients."""

import asyncio
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from pydantic_ai import ModelSettings
from pydantic_ai.models import Model, infer_model

from py_agent.config.providers import canonical_model_spec
from py_agent.core.agent.builder import AgentBindings
from py_agent.protocol import ModelCatalogEntry, ReasoningLevel, RunRequest

_EMPTY_CATALOG: Mapping[str, ModelCatalogEntry] = {}


@dataclass(frozen=True, slots=True)
class ResolvedTurn:
    """Validated model and per-turn settings resolved for a single agent turn."""

    model: Model | str | None
    model_settings: ModelSettings | None


def turn_settings(request: RunRequest) -> ModelSettings | None:
    effort = request.reasoning_effort
    if effort is None:
        return None
    return ModelSettings(thinking=effort, thinking_summary=effort is not False)


class TurnModels:
    def __init__(self, bindings: AgentBindings, *, explicit: bool) -> None:
        self.bindings = bindings
        self.explicit = explicit
        self.built_efforts = bindings.providers.wire_efforts(bindings.providers.settings.model)
        self.observed: dict[str, str] = {}
        self.cache: dict[tuple[object, ...], Model] = {}
        self._lock = asyncio.Lock()
        self._stack: AsyncExitStack | None = None
        self._entered_ids: set[int] = set()

    async def __aenter__(self) -> Self:
        async with self._lock:
            if self._stack is None:
                self._stack = AsyncExitStack()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> None:
        async with self._lock:
            stack = self._stack
            self._stack = None
            self._entered_ids.clear()
            self.cache.clear()
        if stack is not None:
            await stack.__aexit__(exc_type, exc_val, exc_tb)

    async def _enter_locked(self, model: Model) -> None:
        stack = self._stack
        model_id = id(model)
        if stack is None or model_id in self._entered_ids:
            return
        try:
            await stack.enter_async_context(model)
        except BaseException:
            for key in [k for k, cached in self.cache.items() if cached is model]:
                del self.cache[key]
            raise
        self._entered_ids.add(model_id)

    def _validate_reasoning(
        self, spec: str, effort: ReasoningLevel, entry: ModelCatalogEntry | None
    ) -> None:
        allowed = (
            tuple(entry.reasoning_levels)
            if entry is not None
            else self.bindings.providers.reasoning_levels(spec)
        )
        label = "off" if effort is False else effort
        if (effort is False and len(allowed) == 0) or label in allowed:
            return
        if len(allowed) == 0:
            msg = f"Model '{spec}' does not support reasoning effort '{label}'."
        else:
            supported = ", ".join(allowed)
            msg = f"Unsupported reasoning effort '{label}' for {spec}. Supported: {supported}"
        raise ValueError(msg)

    def _validate_injected_window(
        self, spec: str, requested: int, default_model: Model | str | None
    ) -> None:
        providers = self.bindings.providers
        known = providers.settings.context_window(spec) or providers.discovered_window(spec)
        if known is None and isinstance(default_model, Model):
            profile_window = default_model.profile.get("context_window")
            if (
                isinstance(profile_window, int)
                and not isinstance(profile_window, bool)
                and profile_window > 0
            ):
                known = profile_window
        if known is None or requested != known:
            msg = f"Context window override is not supported for injected default model '{spec}'."
            raise ValueError(msg)

    def _max_context_window(self, spec: str, entry: ModelCatalogEntry | None) -> int | None:
        providers = self.bindings.providers
        details = providers.metadata.get(spec)
        max_win = (details.max_context_window if details is not None else None) or (
            entry.max_context_window if entry is not None else None
        )
        adv_win = (
            (details.context_window if details is not None else None)
            or (entry.context_window if entry is not None else None)
            or providers.settings.context_window(spec)
        )
        return max_win or adv_win or providers.profile_context_window(spec)

    def _validate_context_window(
        self, spec: str, requested: int, entry: ModelCatalogEntry | None
    ) -> None:
        bound = self._max_context_window(spec, entry)
        if bound is None:
            msg = (
                f"Context window override is not supported for {spec} "
                "(no known context window limit)."
            )
            raise ValueError(msg)
        if requested > bound:
            msg = f"Context window {requested} exceeds maximum {bound} for {spec}."
            raise ValueError(msg)

    def _is_custom_fast(self, spec: str, entry: ModelCatalogEntry | None) -> bool:
        providers = self.bindings.providers
        prefix = spec.partition(":")[0].partition("@")[0]
        return (
            providers.metadata.get(spec) is None
            and prefix in providers.custom
            and entry is not None
            and entry.fast_supported is True
        )

    async def acquire(
        self,
        override: str | None,
        *,
        fast_mode: bool | None,
        context_window: int | None = None,
        allow_custom_fast: bool = False,
    ) -> Model | str | None:
        def _get() -> Model | str | None:
            if context_window is None and not allow_custom_fast:
                return self.resolve(override, fast_mode=fast_mode)
            return self._resolve(
                override,
                fast_mode=fast_mode,
                context_window=context_window,
                allow_custom_fast=allow_custom_fast,
            )

        if self._stack is None:
            return _get()
        async with self._lock:
            model = _get()
            if isinstance(model, Model):
                await self._enter_locked(model)
            return model

    async def for_turn(
        self,
        request: RunRequest,
        *,
        default_model: Model | str | None = None,
        catalog: Mapping[str, ModelCatalogEntry] = _EMPTY_CATALOG,
    ) -> ResolvedTurn:
        spec = canonical_model_spec(
            request.model_override or self.bindings.providers.settings.model
        )
        entry = catalog.get(spec)
        injected_default = self.explicit and request.model_override is None
        if not injected_default and entry is not None and not entry.available:
            msg = f"Model '{spec}' is not available."
            raise ValueError(msg)
        if request.reasoning_effort is not None and not injected_default:
            self._validate_reasoning(spec, request.reasoning_effort, entry)
        if request.context_window is not None:
            if injected_default:
                self._validate_injected_window(spec, request.context_window, default_model)
            else:
                self._validate_context_window(spec, request.context_window, entry)
        if injected_default:
            model = await self.acquire(None, fast_mode=request.fast_mode)
        else:
            model = await self.acquire(
                request.model_override,
                fast_mode=request.fast_mode,
                context_window=request.context_window,
                allow_custom_fast=request.fast_mode is True and self._is_custom_fast(spec, entry),
            )
        if self.observed.get(request.thread_id) != spec:
            self.bindings.tools.by_thread.pop(request.thread_id, None)
            self.observed[request.thread_id] = spec
        return ResolvedTurn(model=model, model_settings=turn_settings(request))

    def resolve(self, override: str | None, *, fast_mode: bool | None) -> Model | str | None:
        return self._resolve(override, fast_mode=fast_mode, context_window=None)

    def _resolve(
        self,
        override: str | None,
        *,
        fast_mode: bool | None,
        context_window: int | None,
        allow_custom_fast: bool = False,
    ) -> Model | str | None:
        providers = self.bindings.providers
        settings = providers.settings
        spec = canonical_model_spec(override or settings.model)
        window = (
            context_window
            if context_window is not None
            else (settings.context_window(spec) or providers.discovered_window(spec))
        )
        efforts = providers.wire_efforts(spec)
        as_built = (
            context_window is None
            and (settings.context_window(spec) is not None or window is None)
            and efforts == self.built_efforts
        )
        if (
            override is None
            and fast_mode is None
            and context_window is None
            and (self.explicit or as_built)
        ):
            return None
        details = providers.metadata.get(spec)
        if (
            fast_mode is True
            and not allow_custom_fast
            and (details is None or details.fast_supported is not True)
        ):
            msg = f"Fast mode is not advertised for {spec}. Refresh the catalog first."
            raise ValueError(msg)
        key = (spec, fast_mode, window) if efforts is None else (spec, fast_mode, window, efforts)
        if (cached := self.cache.get(key)) is not None:
            return cached
        resolved = (
            providers.resolve(spec, fast_mode=fast_mode, context_window=context_window)
            if context_window is not None
            else providers.resolve(spec, fast_mode=fast_mode)
        )
        if self.bindings.background is not None and isinstance(resolved, str):
            resolved = infer_model(resolved)
        if isinstance(resolved, Model):
            self.cache[key] = resolved
        return resolved
