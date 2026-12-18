"""Anthropic Claude subscription provider via Claude Agent SDK + FastMCP (`claude:<model>`)."""

from pydantic_ai.settings import ModelSettings

from py_agent.config import PySettings
from py_agent.providers.claude.auth import (
    PROVIDER_NAME,
    ClaudeBinaryInfo,
    is_claude_authenticated,
    login_interactive,
    resolve_claude_binary,
)
from py_agent.providers.claude.model import DEFAULT_MODELS, ClaudeModel
from py_agent.providers.claude.provider import ClaudeProvider


def build_model(
    model_name: str,
    *,
    settings: ModelSettings | None = None,
    py_settings: PySettings | None = None,
) -> ClaudeModel:
    """Construct a ClaudeModel for `claude:<model_name>`."""
    provider = ClaudeProvider(settings=py_settings)
    return ClaudeModel(model_name, provider=provider, settings=settings)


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
