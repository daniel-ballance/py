"""Anthropic Claude subscription provider via Claude Agent SDK + FastMCP (`claude:<model>`)."""

lazy from pydantic_ai.profiles import ModelProfile
lazy from pydantic_ai.settings import ModelSettings

from py_agent.config import PySettings
from py_agent.providers.claude.auth import (
    PROVIDER_NAME,
    ClaudeBinaryInfo,
    is_claude_authenticated,
    login_interactive,
    resolve_claude_binary,
)
lazy from py_agent.providers.claude.model import DEFAULT_MODELS, ClaudeModel
lazy from py_agent.providers.claude.provider import ClaudeProvider


def build_model(
    model_name: str,
    *,
    settings: ModelSettings | None = None,
    py_settings: PySettings | None = None,
    efforts: tuple[str, ...] | None = None,
) -> ClaudeModel:
    """Construct a ClaudeModel for `claude:<model_name>`.

    `efforts` are the levels Claude Code reported for the model: one without `off` cannot stop
    thinking, whatever the Anthropic API profile says.
    """
    provider = ClaudeProvider(settings=py_settings)
    live = None
    if efforts is not None and len(efforts) > 0:
        live = ModelProfile(thinking_always_enabled="off" not in efforts)
    return ClaudeModel(model_name, provider=provider, profile=live, settings=settings)


__all__ = [
    "DEFAULT_MODELS",
    "PROVIDER_NAME",
    "ClaudeBinaryInfo",
    "ClaudeModel",
    "ClaudeProvider",
    "build_model",
    "is_claude_authenticated",
    "login_interactive",
    "resolve_claude_binary",
]
