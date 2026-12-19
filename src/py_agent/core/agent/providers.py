"""Bind active provider plugins to the Pydantic AI model fallback."""

from dataclasses import replace

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model

from py_agent.config import PySettings
from py_agent.plugins import PluginRegistry, ProviderExtension
from py_agent.plugins.builtin import SubscriptionPlugin
from py_agent.providers import PROVIDERS, parse_provider_model, resolve_model


class ProviderBindings:
    """Keep provider lookup local to a single agent configuration."""

    def __init__(self, settings: PySettings, plugins: PluginRegistry) -> None:
        self.settings = settings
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

    def resolve(self, model_ref: Model | str) -> Model | str:
        if not isinstance(model_ref, str):
            return model_ref
        parsed = parse_provider_model(model_ref)
        if parsed is None:
            return model_ref
        prefix, profile, model_id = parsed
        if (extension := self.custom.get(prefix)) is not None:
            return extension.resolve(model_id, profile)
        if prefix in PROVIDERS and prefix not in self.subscriptions and prefix != "openai-codex":
            msg = f"Subscription provider '{prefix}' is disabled. Enable its plugin first."
            raise UserError(msg)
        return resolve_model(model_ref, py_settings=self.settings)
