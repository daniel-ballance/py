"""Reasoning levels follow what each provider reports live, in the catalog and on the wire."""

import json
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.config import PySettings
from py_agent.core.agent.providers import ProviderBindings, reasoning_levels_for
from py_agent.core.session import LocalRuntime
from py_agent.plugins.builtin import builtin_registry
from py_agent.providers import discovery, registry, resolve_model
from py_agent.providers.claude import build_model as build_claude_model
from py_agent.providers.claude.session import ClaudeSession
from py_agent.providers.claude.settings import resolve_claude_settings
from py_agent.providers.discovery import parse_x_models_payload, save_cached_provider_models
from py_agent.providers.google_ai import launch as acp_launch
from py_agent.providers.google_ai.launch import ACPSessionLaunch, open_acp_session
from py_agent.providers.metadata import (
    DiscoveredModel,
    parse_claude_models_payload,
    parse_codex_models_payload,
)
from py_agent.providers.x import build_model as build_x_model

_GROK_LEVELS = ("low", "medium", "high", "xhigh")


def _accepted(model: Model) -> object:
    return dict(model.profile).get("openai_reasoning_efforts")


def _select(option_id: str, *values: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=option_id, type="select", options=[SimpleNamespace(value=v) for v in values]
    )


class _FakeACP:
    """An ACP agent whose reasoning levels depend on the selected model."""

    levels: dict[str, tuple[str, ...] | None] = {  # noqa: RUF012
        "gemini-4-neon": ("low", "medium", "high", "xhigh"),
        "gemini-4-carbon": ("low", "medium", "high"),
        "gemini-pro-orchestrator": None,
    }

    def _options(self, model: str) -> list[SimpleNamespace]:
        options = [_select("model", *self.levels)]
        if (levels := self.levels[model]) is not None:
            options.append(_select("thought_level", *levels))
        return options

    async def initialize(self, **_kwargs: object) -> None:
        return None

    async def new_session(self, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(session_id="s1", config_options=self._options("gemini-4-neon"))

    async def set_config_option(
        self, *, config_id: str, session_id: str, value: str | bool
    ) -> SimpleNamespace:
        assert (config_id, session_id) == ("model", "s1")
        if value not in self.levels:
            msg = "unknown model"
            raise ValueError(msg)
        return SimpleNamespace(config_options=self._options(str(value)))

    async def prompt(self, **_kwargs: object) -> None:
        return None

    async def cancel(self, **_kwargs: object) -> None:
        return None


def test_catalog_levels_keep_unreported_distinct_from_none_offered() -> None:
    (astra,) = parse_codex_models_payload(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "gpt-6.3-astra",
                        "supported_reasoning_levels": [
                            {"effort": level}
                            for level in ("max", "low", "ultra", "persistent", "xhigh")
                        ],
                    }
                ]
            }
        )
    )
    spec = "openai-codex:gpt-6.3-astra"
    # `ultra` and `persistent` are Codex client modes: the backend rejects them as efforts.
    assert reasoning_levels_for(spec, astra) == ("low", "xhigh", "max")
    assert reasoning_levels_for(spec, DiscoveredModel(id="gpt-6.3-astra")) == (
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    orchestrator = DiscoveredModel(id="gemini-pro-orchestrator", efforts=())
    assert reasoning_levels_for("google-ai:gemini-pro-orchestrator", orchestrator) == ()


def test_x_discovery_reports_levels_and_requests_send_them() -> None:
    payload = json.dumps(
        {
            "data": [
                {"id": "grok-4.7", "capabilities": {"reasoning_effort": list(_GROK_LEVELS)}},
                {"id": "grok-4.20-0309-reasoning"},
            ]
        }
    )
    grok, legacy = parse_x_models_payload(payload)
    assert (grok.efforts, legacy.efforts) == (_GROK_LEVELS, None)

    static = build_x_model("grok-4.7", py_settings=PySettings())
    assert _accepted(static) == frozenset({"low", "medium", "high"})
    live = build_x_model("grok-4.7", py_settings=PySettings(), efforts=grok.efforts)
    assert _accepted(live) == frozenset(_GROK_LEVELS)
    assert live.profile["openai_responses_supports_websocket"] is False


def test_claude_model_cannot_disable_thinking_claude_code_keeps_on() -> None:
    always_on = ("low", "medium", "high", "xhigh", "max")
    sonnet, opus, haiku = parse_claude_models_payload(
        {
            "models": [
                {
                    "resolvedModel": "claude-sonnet-5-5",
                    "supportedEffortLevels": list(always_on),
                    "supportsThinkingOff": False,
                },
                {
                    "resolvedModel": "claude-opus-4-8",
                    "supportedEffortLevels": list(always_on),
                    "supportsThinkingOff": True,
                },
                {"resolvedModel": "claude-haiku-4-5", "supportsThinkingOff": True},
            ]
        }
    )
    assert (sonnet.efforts, opus.efforts) == (always_on, ("off", *always_on))
    budget_levels = reasoning_levels_for("claude:claude-haiku-4-5", haiku)
    assert haiku.efforts is None
    assert {"off", "high"} <= set(budget_levels)
    for efforts, expected in (
        (None, (None, {"type": "disabled"})),
        (("off", *always_on), (None, {"type": "disabled"})),
        (always_on, ("low", {"type": "adaptive"})),
    ):
        model = build_claude_model("claude-sonnet-5-5", py_settings=PySettings(), efforts=efforts)
        session = model._session
        assert isinstance(session, ClaudeSession)
        assert resolve_claude_settings({"thinking": False}, profile=session._profile) == expected


async def test_antigravity_levels_follow_the_selected_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    conn = _FakeACP()
    found = [
        await discovery._acp_model_efforts(conn, "s1", "model", name)
        for name in (*conn.levels, "missing")
    ]
    assert found == [("low", "medium", "high", "xhigh"), ("low", "medium", "high"), (), None]

    @asynccontextmanager
    async def _spawn(*_args: object, **_kwargs: object) -> AsyncGenerator[tuple[_FakeACP, None]]:
        yield conn, None

    monkeypatch.setattr(acp_launch, "spawn_acp_agent_process", _spawn)
    monkeypatch.setattr(discovery, "spawn_acp_agent_process", _spawn)
    monkeypatch.setattr(
        discovery,
        "GoogleAIProvider",
        lambda **_kwargs: SimpleNamespace(
            binary=SimpleNamespace(path=Path("agy")), disable_telemetry=True
        ),
    )
    settings = PySettings(workspace=tmp_path)
    assert await discovery.discover_google_ai_models(settings) == [
        DiscoveredModel(id=name, efforts=() if levels is None else levels)
        for name, levels in conn.levels.items()
    ]
    monkeypatch.setattr(conn, "_options", lambda _model: [])
    assert await discovery.discover_google_ai_models(settings) == []
    assert await discovery._acp_model_efforts(conn, "s1", "model", "gemini-4-neon") == ()

    async def _silent(**_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace()

    monkeypatch.setattr(conn, "set_config_option", _silent)
    assert await discovery._acp_model_efforts(conn, "s1", "model", "gemini-4-neon") is None
    monkeypatch.undo()
    monkeypatch.setattr(acp_launch, "spawn_acp_agent_process", _spawn)
    for model, expected in (
        ("gemini-4-carbon", ("low", "medium", "high")),
        ("gemini-pro-orchestrator", None),
        ("missing", ("low", "medium", "high", "xhigh")),
    ):
        launch = ACPSessionLaunch(
            client=object(),
            binary_path=Path("agy"),
            disable_telemetry=True,
            env={},
            acp_cwd=str(tmp_path),
            server_name="py",
            bridge_url="http://127.0.0.1:1/mcp",
            bridge_headers={},
            effective_instructions="",
            model_name=model,
        )
        async with AsyncExitStack() as stack:
            _conn, _session, thinking = await open_acp_session(stack, launch)
        assert (thinking.allowed_values if thinking else None) == expected


async def test_runtime_uses_cached_live_levels_from_the_first_turn(tmp_path: Path) -> None:
    save_cached_provider_models({"x": [DiscoveredModel(id="grok-4.7", efforts=_GROK_LEVELS)]})
    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "levels.db",
        model="x:grok-4.7",
        reasoning_effort="max",
    )
    providers = ProviderBindings(settings, builtin_registry(settings))
    assert providers.reasoning_levels("x:grok-4.7") == _GROK_LEVELS
    assert providers.reasoning_levels("x:grok-4.5") == ("low", "medium", "high")
    built = providers.resolve("x:grok-4.7")
    assert not isinstance(built, str)
    assert _accepted(built) == frozenset(_GROK_LEVELS)

    def _echo(_msgs: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("ok")])

    runtime = LocalRuntime(settings)
    info = runtime.session_info("t")
    assert (info.reasoning_effort, info.reasoning_levels) == ("xhigh", list(_GROK_LEVELS))
    turns = runtime._override_models
    assert turns.resolve(None, fast_mode=None) is None

    # A refresh that reports different levels rebuilds the model the next turn uses.
    wider = (*_GROK_LEVELS, "max")
    turns.bindings.providers.metadata["x:grok-4.7"] = DiscoveredModel(id="grok-4.7", efforts=wider)
    rebuilt = turns.resolve(None, fast_mode=None)
    assert rebuilt is not None
    assert not isinstance(rebuilt, str)
    assert _accepted(rebuilt) == frozenset(wider)
    assert turns.resolve(None, fast_mode=None) is rebuilt

    explicit = LocalRuntime(settings, model=FunctionModel(_echo))
    explicit._override_models.bindings.providers.metadata.clear()
    assert explicit._override_models.resolve(None, fast_mode=None) is None


def test_codex_sends_max_once_signed_in_and_stays_lazy_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = "openai-codex:gpt-6.3-astra"
    built: list[dict[str, object]] = []

    def _model(name: str, **kwargs: object) -> FunctionModel:
        built.append({"name": name, **kwargs})
        return FunctionModel(lambda _msgs, _info: ModelResponse(parts=[TextPart("ok")]))

    monkeypatch.setattr(registry, "OpenAICodexModel", _model)
    assert isinstance(resolve_model(spec, py_settings=PySettings()), FunctionModel)
    assert built == [
        {
            "name": "gpt-6.3-astra",
            "profile": {"openai_responses_supports_max_reasoning_effort": True},
            "settings": None,
        }
    ]
    assert resolve_model("openai-codex:o3", py_settings=PySettings()) == "openai-codex:o3"

    def _signed_out(_name: str, **_kwargs: object) -> FunctionModel:
        msg = "No Codex CLI credentials found"
        raise UserError(msg)

    monkeypatch.setattr(registry, "OpenAICodexModel", _signed_out)
    assert resolve_model(spec, py_settings=PySettings()) == spec
