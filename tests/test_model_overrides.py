"""Model-specific budgets and subscription options in Py's existing config layers."""

from functools import partial
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.providers.openai_codex import OpenAICodexCredentials, OpenAICodexProvider

from py_agent.config import PySettings, load_settings
from py_agent.core.agent.providers import ProviderBindings, _WindowModel
from py_agent.plugins.builtin import builtin_registry
from py_agent.providers import discover_model_catalog
from py_agent.providers.claude import ClaudeModel, ClaudeProvider


def test_trusted_overrides_merge_aliases_and_keep_catalog_in_sync(tmp_path: Path) -> None:
    config = tmp_path / "global.toml"
    config.write_text(
        'model = "chatgpt:gpt-6.3-astra"\n'
        '[model_overrides."chatgpt:gpt-6.3-astra"]\n'
        'service_tier = "fast"\ncontext_window = 100000\n'
        '[model_overrides."x@work:grok-4.7"]\ncontext_window = 95000\n'
    )
    project = tmp_path / ".py/config.toml"
    project.parent.mkdir()
    project.write_text('[model_overrides."openai-codex:gpt-6.3-astra"]\ncontext_window = 80000\n')
    isolated = load_settings(workspace=tmp_path, global_config=config, project_trusted=False)
    assert isolated.context_window(isolated.model) == 100000
    settings = load_settings(workspace=tmp_path, global_config=config, project_trusted=True)
    assert settings.context_window("x@work:grok-4.7") == 95000
    assert settings.context_window("x:grok-4.7") is None
    assert settings.context_window(settings.model) == 80000
    catalog = discover_model_catalog(settings, include_unavailable=True)
    entry = next(m for m in catalog if m.spec == "openai-codex:gpt-6.3-astra")
    assert entry.context_window == 80000
    assert settings.model_overrides[entry.spec].model_dump()["service_tier"] == "fast"


async def test_budget_preserves_service_tier_and_independent_provider_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    credentials = OpenAICodexCredentials(
        access_token="test-access", refresh_token="test-refresh", account_id="test-account"
    )
    provider = OpenAICodexProvider(credentials=credentials)
    monkeypatch.setattr(
        "py_agent.providers.registry.OpenAICodexModel",
        partial(OpenAICodexModel, provider=provider),
    )
    settings = PySettings(
        model_overrides={
            "chatgpt:gpt-6.3-astra": {"context_window": 80000, "service_tier": "fast"},
            "claude:claude-opus-5-5": {"fast_mode": True, "context_window": 85000},
        }
    )
    providers = ProviderBindings(settings, builtin_registry(settings))
    model = providers.resolve("openai-codex:gpt-6.3-astra")
    assert isinstance(model, _WindowModel)
    assert model.context_window == model.profile["context_window"] == 80000
    assert model.settings == {"openai_service_tier": "priority"}
    assert model.profile["supports_compaction_on_demand"] is False
    standard = providers.resolve("chatgpt:gpt-6.2-sol")
    assert isinstance(standard, _WindowModel | OpenAICodexModel)
    assert dict(standard.profile)["openai_responses_supports_max_reasoning_effort"] is True
    assert standard.settings is None
    assert providers.resolve("openai:gpt-6.3-astra") == "openai:gpt-6.3-astra"
    async with model.independent_session() as stateless:
        assert stateless is model
    claude = providers.resolve("claude:claude-opus-5-5")
    assert isinstance(claude, _WindowModel)
    async with claude.independent_session() as child:
        assert isinstance(child, _WindowModel)
        assert child.wrapped is not claude.wrapped
        assert child.context_window == child.profile["context_window"] == 85000
        assert isinstance(child.wrapped, ClaudeModel)
        assert child.wrapped._session_provider.fast_mode(child.model_name) is True
    assert ClaudeProvider(settings=settings).fast_mode("claude-sonnet-5-5") is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"chatgpt:one": {"fast_mode": True}},
        {"claude:two": {"service_tier": "fast"}},
        {"claude:two": {"fast_mode": "yes"}},
        {"chatgpt:one": {"service_tier": "faster"}},
        {"chatgpt:one": {}, "openai-codex:one": {}},
        {"x:one": {"context_window": 0}},
        {"x:one": {"context_window": True}},
        {"x:*": {"context_window": 100}},
        {"one": {"context_window": 100}},
        {"google-ai:one": {"unknown": True}},
    ],
)
def test_invalid_model_overrides_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        PySettings(model_overrides=overrides)
