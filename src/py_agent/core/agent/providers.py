"""Bind active provider plugins to the Pydantic AI model fallback."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfile, merge_profile

from py_agent._shims.pydantic_ai_slim.private import lookup_context_window
from py_agent.config import PySettings
from py_agent.config.providers import canonical_model_spec
from py_agent.core.agent.reasoning import (
    order_reasoning_levels,
    resolve_model_profile,
    supported_reasoning_levels,
)
from py_agent.plugins import PluginRegistry, ProviderExtension
from py_agent.plugins.builtin import SubscriptionPlugin
from py_agent.plugins.contracts import IndependentSessions
from py_agent.providers import PROVIDERS, parse_provider_model, resolve_model
from py_agent.providers.discovery import load_cached_provider_models
from py_agent.providers.metadata import DiscoveredModel, with_speed


class _WindowModel(WrapperModel):
    """Override the local token budget without editing a shared provider model."""

    def __init__(self, model: Model | str, window: int) -> None:
        super().__init__(model)
        self._window = window

    @property
    def context_window(self) -> int:
        return self._window

    @property
    def profile(self) -> ModelProfile:
        return merge_profile(self.wrapped.profile, ModelProfile(context_window=self._window))

    @asynccontextmanager
    async def independent_session(self) -> AsyncGenerator[Model]:
        if isinstance(self.wrapped, IndependentSessions):
            async with self.wrapped.independent_session() as model:
                yield _WindowModel(model, self._window)
        else:
            yield self


_LIVE_EFFORT_PREFIXES = ("x:", "claude:")


def reasoning_levels_for(spec: str, details: DiscoveredModel | None) -> tuple[str, ...]:
    """Return what the provider reported for the model, else what its profile accepts."""
    if details is None or details.efforts is None:
        return supported_reasoning_levels(spec)
    return order_reasoning_levels(details.efforts)


def last_cached_details() -> dict[str, DiscoveredModel]:
    """Read the last catalog on disk, so the first turn knows what a later refresh confirms."""
    return {
        f"{prefix}:{item.id}": item
        for prefix, models in load_cached_provider_models(max_age_seconds=None).items()
        for item in models
        if isinstance(item, DiscoveredModel)
    }


class ProviderBindings:
    """Keep provider lookup local to a single agent configuration."""

    def __init__(self, settings: PySettings, plugins: PluginRegistry) -> None:
        self.settings = settings
        self.metadata = last_cached_details()
        self.registry = plugins
        self.subscriptions = frozenset(
            p.prefix for p in plugins.plugins if isinstance(p, SubscriptionPlugin)
        )
        self.custom: dict[str, ProviderExtension] = {}
        for plugin in plugins.plugins:
            provider = plugin.provider(plugins.context_for(plugin, settings))
            if provider is None:
                continue
            prefix = provider.prefix.strip().lower()
            if not prefix or prefix in self.custom or prefix in PROVIDERS or prefix == "chatgpt":
                msg = f"Duplicate or reserved provider prefix: {prefix!r}"
                raise ValueError(msg)
            self.custom[prefix] = replace(provider, prefix=prefix)

    def discovered_window(self, spec: str) -> int | None:
        details = self.metadata.get(canonical_model_spec(spec))
        return details.context_window if details else None

    def profile_context_window(self, spec: str) -> int | None:
        """Return the model's positive context window from its static profile, if known.

        Anthropic profiles carry no window, so theirs comes from pricing data.
        """
        profile = resolve_model_profile(spec)
        window = profile.get("context_window") if profile is not None else None
        if isinstance(window, int) and not isinstance(window, bool) and window > 0:
            return window
        provider, _, model_name = canonical_model_spec(spec).partition(":")
        return lookup_context_window(provider, model_name) if provider == "anthropic" else None

    def reasoning_levels(self, spec: str) -> tuple[str, ...]:
        """Prefer the levels the provider reported live over the static model profile."""
        return reasoning_levels_for(spec, self.metadata.get(canonical_model_spec(spec)))

    def wire_efforts(self, spec: str) -> tuple[str, ...] | None:
        """Levels a model must be rebuilt with, because its backend's profile cannot list them."""
        key = canonical_model_spec(spec)
        details = self.metadata.get(key)
        return details.efforts if details and key.startswith(_LIVE_EFFORT_PREFIXES) else None

    def resolve(
        self,
        model_ref: Model | str,
        *,
        fast_mode: bool | None = None,
        context_window: int | None = None,
    ) -> Model | str:
        if not isinstance(model_ref, str):
            return model_ref
        settings = self.settings
        if fast_mode is not None:
            settings = with_speed(settings, model_ref, fast=fast_mode)
        parsed = parse_provider_model(model_ref)
        if parsed is None:
            return model_ref
        prefix, profile, model_id = parsed
        if prefix in PROVIDERS and prefix not in self.subscriptions and prefix != "openai-codex":
            msg = f"Subscription provider '{prefix}' is disabled. Enable its plugin first."
            raise UserError(msg)
        if (extension := self.custom.get(prefix)) is not None:
            model = extension.resolve(model_id, profile)
        else:
            model = resolve_model(
                model_ref, py_settings=settings, efforts=self.wire_efforts(model_ref)
            )
        window = (
            context_window
            if context_window is not None
            else (settings.context_window(model_ref) or self.discovered_window(model_ref))
        )
        return _WindowModel(model, window) if window is not None else model
