"""Fast local model catalog builder across signed-in subscriptions and API-key providers."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase

from py_agent._shims.pydantic_ai_private import lookup_context_window
from py_agent.config import PySettings, configured_api_providers
from py_agent.config.providers import canonical_model_spec
from py_agent.providers.discovery import (
    discover_subscription_models_async,
    load_cached_provider_models,
)
from py_agent.providers.metadata import DiscoveredModel, ModelListing, configured_fast, model_id
from py_agent.providers.registry import check_provider_status, parse_provider_model

CLAUDE_DEFAULT_MODELS: tuple[str, ...] = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-opus-4-8",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
)

GOOGLE_AI_DEFAULT_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.1-pro-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
)

X_DEFAULT_MODELS: tuple[str, ...] = (
    "grok-4.7",
    "grok-4.6",
    "grok-4.5",
    "grok-4.3",
    "grok-latest",
    "grok-build-latest",
)

OPENAI_CODEX_MODELS: tuple[str, ...] = (
    "gpt-6.3-astra",
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6-astra",
    "gpt-6-luna",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
)

SUBSCRIPTION_MODELS: dict[str, tuple[str, ...]] = {
    "openai-codex": OPENAI_CODEX_MODELS,
    "claude": CLAUDE_DEFAULT_MODELS,
    "x": X_DEFAULT_MODELS,
    "google-ai": GOOGLE_AI_DEFAULT_MODELS,
}

API_PROVIDER_MODELS: dict[str, tuple[str, ...]] = {
    "openai": OPENAI_CODEX_MODELS,
    "anthropic": CLAUDE_DEFAULT_MODELS,
    "google": GOOGLE_AI_DEFAULT_MODELS,
    "xai": X_DEFAULT_MODELS,
}

_CANONICAL_PRICE_PROVIDER: dict[str, str] = {
    "openai-codex": "openai",
    "claude": "anthropic",
    "google-ai": "google",
    "x": "xai",
}


@dataclass(frozen=True, slots=True)
class CatalogModel:
    """One discoverable model entry before protocol serialization."""

    spec: str
    provider: str
    model_id: str
    available: bool = True
    source: str = "subscription"
    context_window: int | None = None
    metadata: DiscoveredModel | None = None
    fast_mode: bool = False


def _context_window_for(provider: str, model_id: str) -> int | None:
    canonical = _CANONICAL_PRICE_PROVIDER.get(provider, provider)
    return lookup_context_window(canonical, model_id)


def _make_entry(
    provider: str,
    item: ModelListing,
    *,
    available: bool,
    source: str,
) -> CatalogModel:
    name = model_id(item)
    details = item if isinstance(item, DiscoveredModel) else None
    return CatalogModel(
        spec=f"{provider}:{name}",
        provider=provider,
        model_id=name,
        metadata=details,
        available=available,
        source=source,
        context_window=(details.context_window if details else None)
        or _context_window_for(provider, name),
    )


def _append_extra_spec(
    entries: list[CatalogModel],
    seen: set[str],
    raw_spec: str,
) -> None:
    cleaned = raw_spec.strip()
    if len(cleaned) == 0 or cleaned in seen or any(ch in cleaned for ch in "*?[]"):
        return
    parsed = parse_provider_model(cleaned)
    if parsed is None:
        return
    provider, profile, model_id = parsed
    prefix = f"{provider}@{profile}" if profile is not None else provider
    spec = f"{prefix}:{model_id}"
    if spec in seen:
        return
    seen.add(spec)
    entries.append(
        CatalogModel(
            spec=spec,
            provider=prefix,
            model_id=model_id,
            available=True,
            source="configured",
            context_window=_context_window_for(provider, model_id),
        )
    )


def _subscriptions(enabled: frozenset[str] | None) -> dict[str, tuple[str, ...]]:
    return {
        p: models for p, models in SUBSCRIPTION_MODELS.items() if enabled is None or p in enabled
    }


def _build_catalog_entries(
    cfg: PySettings,
    *,
    subscription_overrides: dict[str, tuple[ModelListing, ...]],
    include_unavailable: bool,
    subscriptions: frozenset[str] | None = None,
) -> list[CatalogModel]:
    entries: list[CatalogModel] = []
    seen: set[str] = set()

    enabled = _subscriptions(subscriptions)
    for prefix, defaults in enabled.items():
        status = check_provider_status(prefix, settings=cfg)
        ready = status.installed and status.signed_in and status.error is None
        if not ready and not include_unavailable:
            continue
        slugs = subscription_overrides.get(prefix) or defaults
        for slug in slugs:
            spec = f"{prefix}:{model_id(slug)}"
            if spec not in seen:
                seen.add(spec)
                entries.append(_make_entry(prefix, slug, available=ready, source="subscription"))

    api_ready = configured_api_providers()
    for prefix, slugs in API_PROVIDER_MODELS.items():
        ready = prefix in api_ready
        if not ready and not include_unavailable:
            continue
        for slug in slugs:
            spec = f"{prefix}:{slug}"
            if spec not in seen:
                seen.add(spec)
                entries.append(_make_entry(prefix, slug, available=ready, source="api-key"))

    _append_extra_spec(entries, seen, cfg.model)
    for pattern in cfg.scoped_models:
        _append_extra_spec(entries, seen, pattern)
    return [
        replace(
            entry,
            context_window=cfg.context_window(entry.spec) or entry.context_window,
            fast_mode=configured_fast(cfg.model_overrides.get(entry.spec)),
        )
        for entry in entries
    ]


def discover_model_catalog(
    settings: PySettings | None = None,
    *,
    include_unavailable: bool = False,
) -> list[CatalogModel]:
    """Return selectable models using cached live lists + built-in fallback catalogs."""
    cfg = settings or PySettings()
    cached = load_cached_provider_models(max_age_seconds=None)
    return _build_catalog_entries(
        cfg,
        subscription_overrides=cached,
        include_unavailable=include_unavailable,
    )


async def discover_model_catalog_async(
    settings: PySettings | None = None,
    *,
    include_unavailable: bool = False,
    force_refresh: bool = False,
    subscriptions: frozenset[str] | None = None,
) -> list[CatalogModel]:
    """Auto-discover live models from signed-in subscription providers with disk caching."""
    cfg = settings or PySettings()
    ready_prefixes = [
        prefix
        for prefix in _subscriptions(subscriptions)
        if (st := check_provider_status(prefix, settings=cfg)).installed
        and st.signed_in
        and st.error is None
    ]
    live = await discover_subscription_models_async(
        cfg,
        ready_prefixes,
        force_refresh=force_refresh,
    )
    return _build_catalog_entries(
        cfg,
        subscription_overrides=live,
        subscriptions=subscriptions,
        include_unavailable=include_unavailable,
    )


def match_scoped_models(
    specs: Sequence[str],
    patterns: Sequence[str],
) -> list[str]:
    """Resolve ordered scoped model specs from exact names or glob patterns."""
    if len(patterns) == 0:
        return list(specs)
    selected: list[str] = []
    seen: set[str] = set()
    for raw_pattern in patterns:
        pat = canonical_model_spec(raw_pattern.strip())
        if len(pat) == 0:
            continue
        matched_any = False
        for spec in specs:
            if spec == pat or fnmatchcase(spec.lower(), pat.lower()):
                matched_any = True
                if spec not in seen:
                    seen.add(spec)
                    selected.append(spec)
        if (
            not matched_any
            and ":" in pat
            and not any(ch in pat for ch in "*?[]")
            and pat not in seen
        ):
            seen.add(pat)
            selected.append(pat)
    return selected
