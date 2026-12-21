"""Exercise model discovery, switching, and per-request speed without subscription usage."""

import json
from functools import partial
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import RunFinishedEvent
from pydantic import ValidationError
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider
from textual.widgets import OptionList, Static

from py_agent.config import PySettings, resolve_py_home
from py_agent.core.agent.providers import _WindowModel
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.http.server import parse_agent_payload
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.chrome.chrome import format_context_line
from py_agent.interfaces.tui.modals.model_modal import ModelPickerModal
from py_agent.interfaces.tui.session.selection import build_run_request
from py_agent.interfaces.tui.transcript.widgets import SessionStatsCard
from py_agent.protocol import RunRequest
from py_agent.providers import ProviderStatus
from py_agent.providers.claude import ClaudeModel
from py_agent.providers.discovery import load_cached_provider_models, save_cached_provider_models
from py_agent.providers.metadata import (
    DiscoveredModel,
    parse_claude_models_payload,
    parse_codex_models_payload,
)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PySettings:
    monkeypatch.setattr(
        "py_agent.providers.catalog.check_provider_status",
        lambda prefix, **_kw: ProviderStatus(prefix=prefix, installed=True, signed_in=True),
    )
    codex = parse_codex_models_payload(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "small",
                        "context_window": 80000,
                        "max_context_window": 180000,
                        "supported_reasoning_levels": [
                            {"effort": "medium"},
                            {"effort": "high"},
                            {"effort": "ultra"},
                        ],
                        "service_tiers": [{"id": "priority"}],
                        "available_access_programs": {"cyber": ["standard", "daybreak_blue"]},
                        "base_instructions": "ignore me",
                    },
                    {
                        "slug": "basic",
                        "context_window": 32000,
                        "service_tiers": [],
                        "available_access_programs": {"cyber": ["standard"]},
                    },
                ]
            }
        )
    )
    claude = parse_claude_models_payload(
        {
            "models": [
                {
                    "value": "opus",
                    "resolvedModel": "claude-one",
                    "supportsFastMode": True,
                    "supportsThinkingOff": True,
                    "supportedEffortLevels": ["low", "high"],
                },
                {"value": "claude-one"},
            ]
        }
    )
    save_cached_provider_models({"openai-codex": codex, "claude": claude})
    return PySettings(
        model="chatgpt:small",
        workspace=tmp_path,
        enabled_plugins=("chatgpt", "claude"),
        session_db=tmp_path / "history.db",
        model_overrides={"claude:claude-one": {"fast_mode": True, "context_window": 60000}},
    )


async def test_live_metadata_and_legacy_ids_share_the_cache(settings: PySettings) -> None:
    save_cached_provider_models({"x": ["legacy"]})
    cached = load_cached_provider_models()
    assert cached["x"] == ("legacy",)
    assert "ignore me" not in repr(cached)
    assert "daybreak_blue" not in repr(cached)
    runtime = LocalRuntime(settings, model="test")
    catalog = {m.spec: m for m in await runtime.catalog.list_models()}
    codex = catalog["openai-codex:small"]
    assert codex.context_window == 80000
    assert codex.max_context_window == 180000
    assert codex.reasoning_levels == ["medium", "high"]
    assert codex.fast_supported is True
    assert not codex.fast_mode
    assert codex.daybreak_available is True
    assert catalog["openai-codex:basic"].daybreak_available is False
    claude = catalog["claude:claude-one"]
    assert claude.reasoning_levels == ["off", "low", "high"]
    assert claude.context_window == 60000
    assert claude.fast_mode
    assert claude.fast_supported is True
    assert claude.daybreak_available is None


async def test_a_one_provider_agent_reads_only_that_providers_models(settings: PySettings) -> None:
    runtime = LocalRuntime(settings, model="test")
    offered = await runtime.catalog.list_models()
    runtime.catalog.provider = "claude"
    scoped = await runtime.catalog.list_models()
    assert {row.provider for row in offered} > {row.provider for row in scoped} == {"claude"}
    assert scoped == [row for row in offered if row.provider == "claude"]
    cached = runtime.catalog.cached_models()
    assert cached is not None
    assert [row.spec for row in cached] == [row.spec for row in scoped]


async def test_speed_cache_separates_configured_and_selected_requests(
    settings: PySettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = OpenAICodexProvider(
        credentials=OpenAICodexCredentials(
            account_id="test-account", access_token="test-access", refresh_token="test-refresh"
        )
    )
    monkeypatch.setattr(
        "py_agent.providers.registry.OpenAICodexModel", partial(OpenAICodexModel, provider=fake)
    )
    async with LocalRuntime(settings, model="test") as runtime:
        await runtime.catalog.list_models()
        models = runtime._override_models
        fast = models.resolve("chatgpt:small", fast_mode=True)
        assert isinstance(fast, _WindowModel)
        assert fast.context_window == 80000
        assert fast.settings == {"openai_service_tier": "priority"}
        assert models.resolve("openai-codex:small", fast_mode=True) is fast
        normal = models.resolve("chatgpt:small", fast_mode=False)
        assert isinstance(normal, _WindowModel)
        assert normal is not fast
        assert normal.settings is None or "openai_service_tier" not in normal.settings
        for speed, expected in ((None, True), (False, False)):
            model = models.resolve("claude:claude-one", fast_mode=speed)
            assert isinstance(model, _WindowModel)
            assert model.context_window == 60000
            assert isinstance(model.wrapped, ClaudeModel)
            assert model.wrapped._session_provider.fast_mode("claude-one") is expected
        with pytest.raises(ValueError, match="not advertised"):
            models.resolve("chatgpt:basic", fast_mode=True)
        with pytest.raises(ValueError, match="speed selection"):
            models.resolve("openai:small", fast_mode=False)
        runtime._bindings.providers.metadata.clear()
        with pytest.raises(ValueError, match="not advertised"):
            models.resolve("chatgpt:small", fast_mode=True)


@pytest.mark.tui
async def test_picker_stages_fast_until_confirmed(settings: PySettings) -> None:
    app = PyApp(LocalRuntime(settings, model="test"), settings)
    async with app.run_test(size=(110, 34)) as pilot:
        state = app._state
        assert state.reasoning_label == "medium"
        assert app._stream.context_window_tokens == 80000
        await app._handle_slash_command("/model")
        await pilot.pause()
        assert isinstance(app.screen, ModelPickerModal)
        details = app.screen.query_one("#model-details", Static)
        assert "medium / high" in str(details.content)
        assert "Daybreak offered" in str(details.content)
        await pilot.press("ctrl+f")
        assert "Fast requested" in str(details.content)
        await pilot.press("escape")
        assert state.fast_mode is None
        await app._handle_slash_command("/model zzzzz")
        await pilot.pause()
        await pilot.press("ctrl+f", "enter")
        no_match = app.screen.query_one("#model-list", OptionList)
        assert no_match.option_count == 1
        assert no_match.get_option_at_index(0).disabled
        assert "No matches" in str(no_match.get_option_at_index(0).prompt)
        await pilot.press("escape")
        await app._handle_slash_command("/model")
        await pilot.press("ctrl+f", "enter")
        await pilot.pause()
        state.prompt_hooks = (lambda prompt: "tag " + prompt,)
        request = build_run_request(state, "prompt")
        assert request.fast_mode is True
        assert request.prompt == "tag prompt"


@pytest.mark.tui
async def test_switch_refreshes_session_before_first_request(settings: PySettings) -> None:
    app = PyApp(LocalRuntime(settings, model="test"), settings)
    async with app.run_test(size=(110, 34)) as pilot:
        state = app._state
        state.fast_mode = True
        app._stream.context_fraction = 0.75
        app._stream.context_percent = 75
        await app._handle_slash_command("/model claude:claude-one")
        assert state.fast_mode is None
        assert state.fast_requested
        assert state.reasoning_levels == ("off", "low", "high")
        menu = app._modals._host.slash_menu
        assert menu.update_filter("/thinking low")
        assert not menu.update_filter("/thinking medium")
        menu.close()
        assert app._stream.context_window_tokens == 60000
        assert app._stream.context_fraction is None
        assert app._stream.context_percent is None
        await app._handle_slash_command("/model")
        await pilot.pause()
        assert app.screen.query_one("#model-list", OptionList).highlighted == 2
        await pilot.press("ctrl+f", "enter")
        await pilot.pause()
        assert build_run_request(state, "prompt").fast_mode is False
        await app._handle_slash_command("/session")
        await pilot.pause()
        note = str(app.query_one(SessionStatsCard).render())
        assert "window 60k" in note
        assert "Standard" in note
        assert "Pending first request" in note
        assert "Daybreak" not in note
        await app._handle_slash_command("/model chatgpt:basic")
        assert not state.fast_requested
        assert state.fast_mode is None
        assert app._stream.context_window_tokens == 32000
        await app._modals.cycle_model(delta=1)
        assert state.model == "claude:claude-one"
        assert app._stream.context_window_tokens == 60000


async def test_remote_speed_on_turn_and_manual_compaction(
    settings: PySettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    async with LocalRuntime(settings, model=TestModel(call_tools=[])) as local:

        def record(override, *, fast_mode):
            seen.append((override, fast_mode))

        monkeypatch.setattr(local._override_models, "resolve", record)
        transport = httpx2.ASGITransport(app=create_http_app(local))
        async with RemoteHttpRuntime("http://testserver", transport=transport) as remote:
            models = await remote.catalog.list_models()
            assert any(m.spec == "openai-codex:small" and m.fast_supported for m in models)
            request = RunRequest(
                thread_id="turn",
                prompt="hi",
                model_override="claude:claude-one",
                fast_mode=False,
                reasoning_effort="high",
            )
            events = [e async for e in remote.run_stream(request)]
            assert isinstance(events[-1], RunFinishedEvent)
            await remote.compact_session("turn", model_override="claude:claude-one", fast_mode=True)
    assert seen == [("claude:claude-one", False), ("claude:claude-one", True)]


def test_unrecognized_speed_settings_and_malformed_metadata_are_safe() -> None:
    with pytest.raises(ValidationError):
        RunRequest(thread_id="x", prompt="go", fast_mode="true")
    with pytest.raises(ValueError, match="fastMode"):
        parse_agent_payload(
            json.dumps(
                {
                    "threadId": "x",
                    "runId": "r",
                    "messages": [{"role": "user", "id": "u", "content": "hi"}],
                    "tools": [],
                    "context": [],
                    "state": {},
                    "forwardedProps": {"fastMode": "yes"},
                }
            ).encode()
        )
    (model,) = parse_codex_models_payload(
        '{"models":[{"slug":"one","context_window":true,"available_access_programs":{"cyber":42}}]}'
    )
    assert model == DiscoveredModel(id="one")


@pytest.mark.tui
@pytest.mark.parametrize("size", [(80, 24), (66, 20)])
async def test_picker_keeps_rows_visible_with_premium_details(settings: PySettings, size) -> None:
    app = PyApp(LocalRuntime(settings, model="test"), settings)
    async with app.run_test(size=size) as pilot:
        await app._handle_slash_command("/model")
        await pilot.pause()
        await pilot.press("ctrl+f")
        await pilot.pause()
        modal = app.screen
        assert modal.query_one("#model-list", OptionList).size.height >= 3
        hint = modal.query_one(".modal-hint", Static)
        assert hint.region.bottom <= modal.query_one("#model-dialog").content_region.bottom
        await pilot.press("down", "ctrl+f", "enter")
        await pilot.pause()
        assert app._state.model == "openai-codex:basic"
        assert app._state.fast_mode is None


def test_partial_usage_and_fast_discovery() -> None:
    assert format_context_line(5300, None) == "5.3k"
    assert format_context_line(None, None) == "n/a"
    (record,) = parse_codex_models_payload(
        '{"models":[{"slug":"small","additional_speed_tiers":["fast"]}]}'
    )
    assert record.fast_supported is True


@pytest.mark.tui
async def test_save_persists_only_identity_and_manual_model_clears_details(
    settings: PySettings,
) -> None:
    app = PyApp(LocalRuntime(settings, model="test"), settings)
    async with app.run_test(size=(90, 30)) as pilot:
        await app._handle_slash_command("/model")
        await pilot.pause()
        await pilot.press("ctrl+f", "ctrl+s")
        await pilot.pause()
        assert app._state.fast_requested
        saved = (resolve_py_home() / "config.toml").read_text()
        assert "openai-codex:small" in saved
        assert "fast" not in saved
        await app._handle_slash_command("/model custom:unlisted")
        assert app._state.model == "custom:unlisted"
        assert not app._state.reasoning_levels
        assert app._stream.context_window_tokens is None
        assert not app._state.fast_requested


@pytest.mark.tui
async def test_late_context_event_cannot_overwrite_next_model(
    settings: PySettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = PyApp(LocalRuntime(settings, model="test"), settings)
    async with app.run_test(size=(90, 30)) as pilot:

        async def consume(events, transcript, *, on_context_change, on_phase_change, on_steer):
            await app._handle_slash_command("/model claude:claude-one")
            app._stream.context_fraction = 0.9
            app._stream.context_window_tokens = 80000
            on_context_change()

        monkeypatch.setattr(app._stream, "consume_turn", consume)
        await app._execute_turn("hello")
        await pilot.pause()
        assert app._state.model == "claude:claude-one"
        assert app._stream.context_window_tokens == 60000
        assert app._stream.context_fraction is None
