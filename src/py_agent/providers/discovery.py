"""Live model auto-discovery with disk caching across signed-in subscription providers."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack, suppress
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError
lazy import acp
lazy import claude_agent_sdk
lazy import openai
lazy from acp import schema
lazy from pydantic_ai.providers.openai_codex import OpenAICodexProvider

from py_agent._shims.bridge_runtime import spawn_acp_agent_process
from py_agent._shims.claude_sdk import build_claude_discovery_options
from py_agent.config import PySettings, is_offline_models_mode, resolve_py_home
lazy from py_agent.providers.claude.provider import ClaudeProvider
lazy from py_agent.providers.google_ai.acp_config import (
    ACPConnection,
    acp_command_args,
    extract_model_options,
)
lazy from py_agent.providers.google_ai.auth import subprocess_env
lazy from py_agent.providers.google_ai.provider import GoogleAIProvider
lazy from py_agent.providers.x.provider import XProvider

CACHE_TTL_SECONDS = 3600.0
_HTTP_TIMEOUT_SECONDS = 10.0
_SUBPROCESS_TIMEOUT_SECONDS = 15.0
_X_EXCLUDED_TAGS: tuple[str, ...] = ("image", "video", "imagine", "embed")


class _CodexModelItem(BaseModel):
    slug: str = ""
    visibility: str | None = None


class _CodexModelsPayload(BaseModel):
    models: list[_CodexModelItem] = Field(default_factory=list)


class _XModelItem(BaseModel):
    id: str = ""


class _XModelsPayload(BaseModel):
    data: list[_XModelItem] = Field(default_factory=list)


class _CachedProviderEntry(BaseModel):
    updated_at: float
    models: list[str] = Field(default_factory=list)


class _ModelsCacheFile(BaseModel):
    providers: dict[str, _CachedProviderEntry] = Field(default_factory=dict)


class _DiscoveryACPClient:
    """Minimal ACP client stub used strictly during `session/new` model discovery."""

    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        _ = (session_id, update, kwargs)


def parse_codex_models_payload(raw: bytes | str) -> list[str]:
    """Parse `/models` JSON returned by the ChatGPT/Codex backend into ordered slugs."""
    try:
        parsed = _CodexModelsPayload.model_validate_json(raw)
    except ValidationError:
        return []
    slugs = [
        item.slug.strip()
        for item in parsed.models
        if len(item.slug.strip()) > 0 and item.visibility in {None, "list"}
    ]
    return list(dict.fromkeys(slugs))


def parse_x_models_payload(raw: bytes | str) -> list[str]:
    """Parse `/models` JSON returned by the X subscription endpoint, filtering chat models."""
    try:
        parsed = _XModelsPayload.model_validate_json(raw)
    except ValidationError:
        return []
    slugs = [
        item.id.strip()
        for item in parsed.data
        if len(item.id.strip()) > 0 and not any(tag in item.id.lower() for tag in _X_EXCLUDED_TAGS)
    ]
    return list(dict.fromkeys(slugs))


def parse_claude_models_payload(server_info: object) -> list[str]:
    """Parse `ClaudeSDKClient.get_server_info()` into deduplicated canonical Claude IDs."""
    if not isinstance(server_info, Mapping):
        return []
    raw_models = server_info.get("models")
    if not isinstance(raw_models, list):
        return []
    names: list[str] = []
    for entry in raw_models:
        slug: object = None
        if isinstance(entry, str):
            slug = entry
        elif isinstance(entry, Mapping):
            slug = entry.get("resolvedModel") or entry.get("value") or entry.get("id")
        if isinstance(slug, str) and slug.strip().startswith("claude-"):
            names.append(slug.strip())
    return list(dict.fromkeys(names))


def _models_cache_path() -> Path:
    return resolve_py_home() / "cache" / "models.json"


def load_cached_provider_models(
    *,
    max_age_seconds: float | None = CACHE_TTL_SECONDS,
) -> dict[str, tuple[str, ...]]:
    """Read cached live subscription model lists from `~/.py/cache/models.json`."""
    path = _models_cache_path()
    if not path.is_file():
        return {}
    try:
        parsed = _ModelsCacheFile.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError, ValidationError:
        return {}
    now = time.time()
    fresh: dict[str, tuple[str, ...]] = {}
    for prefix, entry in parsed.providers.items():
        if len(entry.models) == 0:
            continue
        if max_age_seconds is not None and (now - entry.updated_at) > max_age_seconds:
            continue
        fresh[prefix] = tuple(dict.fromkeys(entry.models))
    return fresh


def save_cached_provider_models(updates: Mapping[str, list[str] | tuple[str, ...]]) -> None:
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
        cleaned = list(dict.fromkeys(s.strip() for s in slugs if len(s.strip()) > 0))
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


async def discover_openai_codex_models() -> list[str]:
    """Query ChatGPT/Codex backend `/models` using the signed-in OpenAICodexProvider."""
    try:
        async with OpenAICodexProvider() as prov:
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
) -> list[str]:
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


async def discover_claude_models(settings: PySettings) -> list[str]:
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


async def discover_google_ai_models(settings: PySettings) -> list[str]:
    """Query live Antigravity models via `agy acp` `session/new` `config_options`."""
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
            _, models = extract_model_options(getattr(resp, "config_options", None))
            return models
    except ImportError:
        return []
    except OSError, RuntimeError, ValueError, TimeoutError:
        return []


async def discover_subscription_models_async(
    settings: PySettings,
    ready_prefixes: list[str],
    *,
    force_refresh: bool = False,
) -> dict[str, tuple[str, ...]]:
    """Concurrently discover live models for all signed-in subscription providers with caching."""
    cached = {} if force_refresh else load_cached_provider_models()
    if is_offline_models_mode():
        return cached
    probes: dict[str, Callable[[], Awaitable[list[str]]]] = {
        "openai-codex": discover_openai_codex_models,
        "x": lambda: discover_x_models(settings),
        "claude": lambda: discover_claude_models(settings),
        "google-ai": lambda: discover_google_ai_models(settings),
    }
    to_fetch = [p for p in ready_prefixes if p in probes and (force_refresh or p not in cached)]
    if len(to_fetch) == 0:
        return cached
    results = await asyncio.gather(*(probes[p]() for p in to_fetch), return_exceptions=True)
    merged = dict(cached)
    fresh_updates: dict[str, list[str]] = {}
    for prefix, outcome in zip(to_fetch, results, strict=True):
        if isinstance(outcome, list) and len(outcome) > 0:
            merged[prefix] = tuple(outcome)
            fresh_updates[prefix] = outcome
    if len(fresh_updates) > 0:
        save_cached_provider_models(fresh_updates)
    return merged
