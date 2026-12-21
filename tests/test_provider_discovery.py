"""Tests for live subscription model discovery, caching, and OpenAI reasoning summaries."""

import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import RunFinishedEvent, RunStartedEvent
from pydantic_ai import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from py_agent.config import PySettings
from py_agent.core.agent import build_agent
from py_agent.core.session import LocalRuntime
from py_agent.protocol import RunRequest
from py_agent.providers import ProviderStatus
from py_agent.providers import catalog as catalog_mod
from py_agent.providers import discovery as discovery_mod
from py_agent.providers.catalog import discover_model_catalog, discover_model_catalog_async
from py_agent.providers.discovery import (
    discover_subscription_models_async,
    load_cached_provider_models,
    parse_x_models_payload,
    save_cached_provider_models,
)
from py_agent.providers.metadata import (
    DiscoveredModel,
    parse_claude_models_payload,
    parse_codex_models_payload,
)


def test_parse_codex_models_payload_filters_visibility_and_deduplicates() -> None:
    payload = json.dumps(
        {
            "models": [
                {"slug": "gpt-6.3-astra", "visibility": "list"},
                {"slug": "gpt-6.2-sol"},
                {"slug": "gpt-internal", "visibility": "hide"},
                {"slug": "gpt-6.3-astra", "visibility": "list"},
                {"slug": "   "},
            ]
        }
    )
    assert [m.id for m in parse_codex_models_payload(payload)] == ["gpt-6.3-astra", "gpt-6.2-sol"]
    assert parse_codex_models_payload("not valid json") == []


def test_parse_x_models_payload_excludes_media_and_deduplicates() -> None:
    payload = json.dumps(
        {
            "data": [
                {"id": "grok-4-0709"},
                {"id": "grok-imagine-image"},
                {"id": "grok-video-gen"},
                {"id": "grok-embed-v1"},
                {"id": "grok-4-0709"},
                {"id": "grok-4.7-fast"},
            ]
        }
    )
    assert [m.id for m in parse_x_models_payload(payload)] == ["grok-4-0709", "grok-4.7-fast"]
    assert parse_x_models_payload("{") == []


def test_parse_claude_models_payload_extracts_canonical_claude_ids() -> None:
    server_info = {
        "models": [
            {"value": "default", "resolvedModel": "claude-fable-5-2"},
            {"value": "claude-fable-5-1"},
            {"id": "claude-fable-5"},
            "claude-opus-4-6",
            {"value": "claude-fable-5-2"},
            {"value": "non-claude-model"},
            123,
        ]
    }
    assert [m.id for m in parse_claude_models_payload(server_info)] == [
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-fable-5",
        "claude-opus-4-6",
    ]
    assert parse_claude_models_payload(None) == []
    assert parse_claude_models_payload({"models": "bad"}) == []


def test_claude_5_6_catalog_defaults_and_live_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert catalog_mod.CLAUDE_DEFAULT_MODELS[:4] == (
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
    )
    discovered = parse_claude_models_payload(
        {
            "models": [
                {
                    "value": "opus",
                    "resolvedModel": "claude-opus-5-6",
                    "supportedEffortLevels": ["low", "medium", "high", "xhigh", "max"],
                    "supportsThinkingOff": False,
                },
                {
                    "value": "sonnet",
                    "resolvedModel": "claude-sonnet-5-6",
                    "supportedEffortLevels": ["low", "medium", "high", "xhigh", "max"],
                    "supportsThinkingOff": False,
                },
                {
                    "value": "claude-opus-5-5",
                    "resolvedModel": "claude-opus-5-5",
                    "supportedEffortLevels": ["low", "medium", "high", "xhigh", "max"],
                    "supportsFastMode": True,
                    "supportsThinkingOff": False,
                },
            ]
        }
    )
    by_id = {m.id: m for m in discovered}
    for model_id in ("claude-opus-5-6", "claude-sonnet-5-6"):
        assert by_id[model_id].efforts == ("low", "medium", "high", "xhigh", "max")
        assert by_id[model_id].fast_supported is None
    assert by_id["claude-opus-5-5"].fast_supported is True

    monkeypatch.setattr(
        catalog_mod,
        "check_provider_status",
        lambda prefix, **_kw: ProviderStatus(prefix=prefix, installed=True, signed_in=True),
    )
    monkeypatch.setattr(catalog_mod, "configured_api_providers", lambda: frozenset({"anthropic"}))
    entries = {m.spec: m for m in discover_model_catalog(PySettings(workspace=tmp_path))}
    for spec in (
        "claude:claude-opus-5-6",
        "claude:claude-sonnet-5-6",
        "anthropic:claude-opus-5-6",
        "anthropic:claude-sonnet-5-6",
    ):
        assert entries[spec].context_window == 1_000_000


def test_models_disk_cache_roundtrip_merge_ttl_and_corruption() -> None:
    assert load_cached_provider_models() == {}

    save_cached_provider_models({"claude": ["claude-fable-5-2", "claude-fable-5-1"]})
    save_cached_provider_models({"x": ["grok-4.7"]})
    loaded = load_cached_provider_models()
    assert loaded == {
        "claude": ("claude-fable-5-2", "claude-fable-5-1"),
        "x": ("grok-4.7",),
    }

    cache_path = discovery_mod._models_cache_path()
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    raw["providers"]["x"]["updated_at"] = time.time() - 7200.0
    cache_path.write_text(json.dumps(raw), encoding="utf-8")

    fresh = load_cached_provider_models(max_age_seconds=3600.0)
    assert "claude" in fresh
    assert "x" not in fresh
    assert "x" in load_cached_provider_models(max_age_seconds=None)

    cache_path.write_text("corrupt{{{", encoding="utf-8")
    assert load_cached_provider_models() == {}


async def test_discover_subscription_models_async_respects_offline_cache_and_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    fable = [DiscoveredModel(id="claude-fable-5-2"), DiscoveredModel(id="claude-fable-5-1")]

    async def _fake_claude(_settings: PySettings) -> list[DiscoveredModel]:
        calls.append("claude")
        return fable

    async def _fake_codex(_base_url: str | None) -> list[str]:
        calls.append("openai-codex")
        err = "transient backend failure"
        raise RuntimeError(err)

    monkeypatch.setattr(discovery_mod, "discover_claude_models", _fake_claude)
    monkeypatch.setattr(discovery_mod, "discover_openai_codex_models", _fake_codex)
    settings = PySettings(workspace=tmp_path)

    offline = await discover_subscription_models_async(settings, ["claude", "openai-codex"])
    assert offline == {}
    assert calls == []

    monkeypatch.setenv("PY_OFFLINE_MODELS", "0")
    live = await discover_subscription_models_async(settings, ["claude", "openai-codex"])
    assert live == {"claude": tuple(fable)}
    assert calls == ["claude", "openai-codex"]

    calls.clear()
    cached_hit = await discover_subscription_models_async(settings, ["claude"])
    assert cached_hit == {"claude": tuple(fable)}
    assert calls == []

    refreshed = await discover_subscription_models_async(settings, ["claude"], force_refresh=True)
    assert refreshed == {"claude": tuple(fable)}
    assert calls == ["claude"]

    calls.clear()
    save_cached_provider_models({"claude": ["claude-fable-5-2"]})
    upgraded = await discover_subscription_models_async(settings, ["claude"])
    assert upgraded == {"claude": tuple(fable)}, "bare ids cached by an older Py hide live levels"
    assert calls == ["claude"]


async def test_catalog_merges_live_discovered_models_and_reload_forces_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refresh_flags: list[bool] = []

    async def _fake_sub(
        _settings: PySettings,
        _prefixes: list[str],
        *,
        force_refresh: bool = False,
    ) -> dict[str, tuple[str, ...]]:
        refresh_flags.append(force_refresh)
        return {"claude": ("claude-fable-5-2", "claude-opus-4-6")}

    monkeypatch.setattr(
        catalog_mod,
        "check_provider_status",
        lambda prefix, **_kw: ProviderStatus(prefix=prefix, installed=True, signed_in=True),
    )
    monkeypatch.setattr(catalog_mod, "discover_subscription_models_async", _fake_sub)

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "cat.db")
    entries = await discover_model_catalog_async(settings)
    specs = {entry.spec: entry for entry in entries}
    assert "claude:claude-fable-5-2" in specs
    assert specs["claude:claude-fable-5-2"].provider == "claude"
    assert specs["claude:claude-fable-5-2"].available is True

    save_cached_provider_models({"claude": ["claude-fable-5-2"]})
    sync_specs = {entry.spec for entry in discover_model_catalog(settings)}
    assert "claude:claude-fable-5-2" in sync_specs

    def _echo(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("ok")])

    runtime = LocalRuntime(settings, model=FunctionModel(_echo))
    refresh_flags.clear()
    catalog_entries = await runtime.catalog.list_models()
    assert refresh_flags == [False]
    fable_entry = next(e for e in catalog_entries if e.spec == "claude:claude-fable-5-2")
    assert len(fable_entry.reasoning_levels) > 0

    await runtime.catalog.reload()
    assert True in refresh_flags


async def test_build_agent_and_runtime_enable_thinking_summary(tmp_path: Path) -> None:
    captured: list[tuple[object, object]] = []

    def _inspect(_msgs: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        captured.append(
            (
                info.model_request_parameters.thinking,
                (info.model_settings or {}).get("thinking_summary"),
            )
        )
        return ModelResponse(parts=[TextPart("done")])

    async def _stream_inspect(_msgs: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        captured.append(
            (
                info.model_request_parameters.thinking,
                (info.model_settings or {}).get("thinking_summary"),
            )
        )
        yield "done"

    model = FunctionModel(
        _inspect,
        stream_function=_stream_inspect,
        profile=ModelProfile(supports_thinking=True),
    )
    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "think.db",
        reasoning_effort="high",
    )
    agent = build_agent(settings, model=model)
    await agent.run("hi")
    assert captured[-1] == ("high", True)

    settings_off = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "think-off.db",
        reasoning_effort=False,
    )
    agent_off = build_agent(settings_off, model=model)
    await agent_off.run("hi")
    assert captured[-1] == (None, None)

    runtime = LocalRuntime(settings, model=model)
    async with runtime:
        events = [
            ev
            async for ev in runtime.run_stream(
                RunRequest(thread_id="t-think", prompt="hi", reasoning_effort="medium")
            )
        ]
        assert any(isinstance(ev, RunStartedEvent) for ev in events)
        assert any(isinstance(ev, RunFinishedEvent) for ev in events)
        async for _ev in runtime.run_stream(
            RunRequest(thread_id="t-think", prompt="off", reasoning_effort=False)
        ):
            pass

    assert ("medium", True) in captured
    assert (False, False) in captured
