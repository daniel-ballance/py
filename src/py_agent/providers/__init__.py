"""Subscription providers package exports (`x:`, `claude:`, `google-ai:`, `openai-codex:`)."""

from py_agent.providers._storage import JsonCredentialStore
from py_agent.providers.catalog import (
    CatalogModel,
    discover_model_catalog,
    discover_model_catalog_async,
    match_scoped_models,
)
from py_agent.providers.registry import (
    CUSTOM_SUBSCRIPTION_PREFIXES,
    PROVIDERS,
    ProviderSpec,
    ProviderStatus,
    check_provider_status,
    is_custom_subscription_model,
    login_provider,
    parse_provider_model,
    resolve_model,
)

__all__ = [
    "CUSTOM_SUBSCRIPTION_PREFIXES",
    "PROVIDERS",
    "CatalogModel",
    "JsonCredentialStore",
    "ProviderSpec",
    "ProviderStatus",
    "check_provider_status",
    "discover_model_catalog",
    "discover_model_catalog_async",
    "is_custom_subscription_model",
    "login_provider",
    "match_scoped_models",
    "parse_provider_model",
    "resolve_model",
]
