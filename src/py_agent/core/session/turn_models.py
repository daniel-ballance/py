"""Resolve turn and manual compaction overrides without sharing premium and standard clients."""

from pydantic_ai import ModelSettings
from pydantic_ai.models import Model, infer_model

from py_agent.config.providers import canonical_model_spec
from py_agent.core.agent.builder import AgentBindings
from py_agent.protocol import RunRequest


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

    def for_turn(self, request: RunRequest) -> Model | str | None:
        model = self.resolve(request.model_override, fast_mode=request.fast_mode)
        spec = canonical_model_spec(
            request.model_override or self.bindings.providers.settings.model
        )
        if self.observed.get(request.thread_id) != spec:
            self.bindings.tools.by_thread.pop(request.thread_id, None)
            self.observed[request.thread_id] = spec
        return model

    def resolve(self, override: str | None, *, fast_mode: bool | None) -> Model | str | None:
        providers = self.bindings.providers
        settings = providers.settings
        spec = canonical_model_spec(override or settings.model)
        window = settings.context_window(spec) or providers.discovered_window(spec)
        efforts = providers.wire_efforts(spec)
        as_built = settings.context_window(spec) is not None or window is None
        refreshed_levels = efforts != self.built_efforts
        as_built = as_built and not refreshed_levels
        if override is None and fast_mode is None and (self.explicit or as_built):
            return None
        details = providers.metadata.get(spec)
        if fast_mode is True and (details is None or details.fast_supported is not True):
            msg = f"Fast mode is not advertised for {spec}. Refresh the catalog first."
            raise ValueError(msg)
        key = (spec, fast_mode, window) if efforts is None else (spec, fast_mode, window, efforts)
        if (cached := self.cache.get(key)) is not None:
            return cached
        resolved = providers.resolve(spec, fast_mode=fast_mode)
        if self.bindings.background is not None and isinstance(resolved, str):
            resolved = infer_model(resolved)
        if isinstance(resolved, Model):
            self.cache[key] = resolved
        return resolved
