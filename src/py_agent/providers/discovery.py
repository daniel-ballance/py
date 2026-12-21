"""Live model auto-discovery with disk caching across signed-in subscription providers."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError
lazy import acp
lazy import claude_agent_sdk
lazy import openai
lazy from acp import schema

from py_agent._shims.agent_client_protocol.runtime import spawn_acp_agent_process
from py_agent._shims.claude_agent_sdk.cli import build_claude_discovery_options
from py_agent.config import PySettings, is_offline_models_mode, resolve_py_home
from py_agent.providers.metadata import (
    DiscoveredModel,
    ModelListing,
    parse_claude_models_payload,
    parse_codex_models_payload,
    reported_efforts,
)
lazy from py_agent.providers.claude.provider import ClaudeProvider
lazy from py_agent.providers.codex import codex_provider
lazy from py_agent.providers.google_ai.acp_config import (
    ACPConnection,
    acp_command_args,
    extract_model_options,
    extract_thinking_option,
)
lazy from py_agent.providers.google_ai.auth import subprocess_env
lazy from py_agent.providers.google_ai.provider import GoogleAIProvider
lazy from py_agent.providers.x.provider import XProvider

CACHE_TTL_SECONDS = 3600.0
_HTTP_TIMEOUT_SECONDS = 10.0
_SUBPROCESS_TIMEOUT_SECONDS = 15.0
_X_EXCLUDED_TAGS: tuple[str, ...] = ("image", "video", "imagine", "embed")
_DETAILED_PROVIDERS: frozenset[str] = frozenset({"openai-codex", "claude", "google-ai", "x"})


class _XModelItem(BaseModel):
    id: str = ""
    capabilities: dict[str, object] = Field(default_factory=dict)


class _XModelsPayload(BaseModel):
    data: list[_XModelItem] = Field(default_factory=list)


class _CachedProviderEntry(BaseModel):
    updated_at: float
    models: list[ModelListing] = Field(default_factory=list)


class _ModelsCacheFile(BaseModel):
    providers: dict[str, _CachedProviderEntry] = Field(default_factory=dict)


class _DiscoveryACPClient:
    """Minimal ACP client stub used strictly during `session/new` model discovery."""

    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        _ = (session_id, update, kwargs)


def parse_x_models_payload(raw: bytes | str) -> list[DiscoveredModel]:
    """Parse `/models` JSON returned by the X subscription endpoint, filtering chat models."""
    try:
        parsed = _XModelsPayload.model_validate_json(raw)
    except ValidationError:
        return []
    found: dict[str, DiscoveredModel] = {}
    for item in parsed.data:
        name = item.id.strip()
        if len(name) > 0 and not any(tag in name.lower() for tag in _X_EXCLUDED_TAGS):
            efforts = reported_efforts(item.capabilities.get("reasoning_effort"))
            found.setdefault(name, DiscoveredModel(id=name, efforts=efforts))
    return list(found.values())


def _models_cache_path() -> Path:
    return resolve_py_home() / "cache" / "models.json"


def load_cached_provider_models(
    *,
    max_age_seconds: float | None = CACHE_TTL_SECONDS,
) -> dict[str, tuple[ModelListing, ...]]:
    """Read cached live subscription model lists from `~/.py/cache/models.json`."""
    path = _models_cache_path()
    if not path.is_file():
        return {}
    try:
        parsed = _ModelsCacheFile.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError, ValidationError:
        return {}
    now = time.time()
    fresh: dict[str, tuple[ModelListing, ...]] = {}
    for prefix, entry in parsed.providers.items():
        if len(entry.models) == 0:
            continue
        if max_age_seconds is not None and (now - entry.updated_at) > max_age_seconds:
            continue
        fresh[prefix] = tuple(dict.fromkeys(entry.models))
    return fresh


def save_cached_provider_models(updates: Mapping[str, Sequence[ModelListing]]) -> None:
    """Atomically merge discovered provider model lists into `~/.py/cache/models.json`."""
    if len(updates) == 0:
        return
    path = _models_cache_path()
    existing_providers: dict[str, _CachedProviderEntry] = {}
    if path.is_file():
        try:
            existing_providers = dict(
                _ModelsCacheFile.model_validate_json(path.read_text(encoding="utf-8")).providers
            )
        except OSError, ValidationError:
            existing_providers = {}
    now = time.time()
    for prefix, slugs in updates.items():
        cleaned = list(
            dict.fromkeys(
                s.strip() if isinstance(s, str) else s
                for s in slugs
                if not isinstance(s, str) or s.strip()
            )
        )
        if len(cleaned) > 0:
            existing_providers[prefix] = _CachedProviderEntry(updated_at=now, models=cleaned)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        payload = _ModelsCacheFile(providers=existing_providers).model_dump_json(indent=2)
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        return


async def discover_openai_codex_models(base_url: str | None = None) -> list[DiscoveredModel]:
    """Query the ChatGPT/Codex backend's `/models`, or a configured gateway's, when signed in."""
    try:
        async with codex_provider(base_url) as prov:
            raw = await prov.client.with_options(max_retries=0, timeout=_HTTP_TIMEOUT_SECONDS).get(
                "/models",
                cast_to=bytes,
                options={"params": {"client_version": openai.__version__}},
            )
    except ImportError:
        return []
    except OSError, RuntimeError, ValueError, TimeoutError, json.JSONDecodeError:
        return []
    return parse_codex_models_payload(raw)


async def discover_x_models(
    settings: PySettings,
    *,
    profile: str | None = None,
) -> list[DiscoveredModel]:
    """Query `/models` on the signed-in X subscription endpoint."""
    try:
        async with XProvider(profile=profile, settings=settings) as prov:
            raw = await prov.client.with_options(max_retries=0, timeout=_HTTP_TIMEOUT_SECONDS).get(
                "/models",
                cast_to=bytes,
            )
    except ImportError:
        return []
    except OSError, RuntimeError, ValueError, TimeoutError:
        return []
    return parse_x_models_payload(raw)


async def discover_claude_models(settings: PySettings) -> list[DiscoveredModel]:
    """Query live Claude Code model catalog via `ClaudeSDKClient.get_server_info()`."""
    try:
        prov = ClaudeProvider(cli_path=settings.claude_cli_path)
        options = build_claude_discovery_options(prov.binary.path)
        client = claude_agent_sdk.ClaudeSDKClient(options=options)
    except ImportError:
        return []
    except OSError, RuntimeError, ValueError:
        return []
    info: object = None
    try:
        async with asyncio.timeout(_SUBPROCESS_TIMEOUT_SECONDS):
            await client.connect()
            info = await client.get_server_info()
    except OSError, RuntimeError, ValueError, TimeoutError:
        return []
    finally:
        with suppress(OSError, RuntimeError, ValueError):
            await client.disconnect()
    return parse_claude_models_payload(info)


async def _acp_model_efforts(
    conn: ACPConnection, session_id: str, config_id: str, model: str
) -> tuple[str, ...] | None:
    """Select `model` on the discovery session and read the levels it then advertises."""
    try:
        resp = await conn.set_config_option(config_id=config_id, session_id=session_id, value=model)
    except OSError, RuntimeError, ValueError:
        return None
    options = getattr(resp, "config_options", None)
    if options is None:
        return None
    thinking = extract_thinking_option(options)
    if thinking is None:
        return ()
    return None if thinking.is_boolean else reported_efforts(thinking.allowed_values)


async def discover_google_ai_models(settings: PySettings) -> list[DiscoveredModel]:
    """Query live Antigravity models and their reasoning levels via `agy acp` `config_options`."""
    try:
        prov = GoogleAIProvider(
            cli_path=settings.google_ai_cli_path,
            disable_telemetry=settings.google_ai_disable_telemetry,
        )
        binary_path = prov.binary.path
        async with asyncio.timeout(_SUBPROCESS_TIMEOUT_SECONDS), AsyncExitStack() as stack:
            conn: ACPConnection
            conn, _proc = await stack.enter_async_context(
                spawn_acp_agent_process(
                    _DiscoveryACPClient(),
                    binary_path,
                    acp_command_args(disable_telemetry=prov.disable_telemetry),
                    env=subprocess_env(),
                    cwd=str(settings.resolved_workspace),
                )
            )
            await conn.initialize(
                protocol_version=acp.PROTOCOL_VERSION,
                client_capabilities=schema.ClientCapabilities(),
                client_info=schema.Implementation(name="py", version="0.1.0"),
            )
            resp = await conn.new_session(cwd=str(settings.resolved_workspace), mcp_servers=[])
            config_id, models = extract_model_options(getattr(resp, "config_options", None))
            if config_id is None:
                return [DiscoveredModel(id=name) for name in models]
            return [
                DiscoveredModel(
                    id=name,
                    efforts=await _acp_model_efforts(conn, resp.session_id, config_id, name),
                )
                for name in models
            ]
    except ImportError:
        return []
    except OSError, RuntimeError, ValueError, TimeoutError:
        return []


def _cached_without_details(cached: Mapping[str, Sequence[ModelListing]]) -> set[str]:
    """Find providers cached as bare ids, which would hide their levels until the entry expires."""
    return {
        prefix
        for prefix, models in cached.items()
        if prefix in _DETAILED_PROVIDERS
        and not any(isinstance(item, DiscoveredModel) for item in models)
    }


async def discover_subscription_models_async(
    settings: PySettings,
    ready_prefixes: list[str],
    *,
    force_refresh: bool = False,
) -> dict[str, tuple[ModelListing, ...]]:
    """Concurrently discover live models for all signed-in subscription providers with caching."""
    cached = {} if force_refresh else load_cached_provider_models()
    if is_offline_models_mode():
        return cached
    probes: dict[str, Callable[[], Awaitable[Sequence[ModelListing]]]] = {
        "openai-codex": lambda: discover_openai_codex_models(settings.openai_codex_base_url),
        "x": lambda: discover_x_models(settings),
        "claude": lambda: discover_claude_models(settings),
        "google-ai": lambda: discover_google_ai_models(settings),
    }
    stale = _cached_without_details(cached)
    to_fetch = [
        p
        for p in ready_prefixes
        if p in probes and (force_refresh or p not in cached or p in stale)
    ]
    if len(to_fetch) == 0:
        return cached
    results = await asyncio.gather(*(probes[p]() for p in to_fetch), return_exceptions=True)
    merged = dict(cached)
    fresh_updates: dict[str, Sequence[ModelListing]] = {}
    for prefix, outcome in zip(to_fetch, results, strict=True):
        if isinstance(outcome, list) and len(outcome) > 0:
            merged[prefix] = tuple(outcome)
            fresh_updates[prefix] = outcome
    if len(fresh_updates) > 0:
        save_cached_provider_models(fresh_updates)
    return merged
