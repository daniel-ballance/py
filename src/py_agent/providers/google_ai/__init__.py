"""Google AI Ultra subscription provider via Antigravity ACP + FastMCP (`google-ai:<model>`)."""

lazy from pydantic_ai.settings import ModelSettings

from py_agent.config import PySettings
from py_agent.providers.google_ai.auth import (
    PROVIDER_NAME,
    AntigravityBinaryInfo,
    has_antigravity_credentials,
    login_interactive,
    resolve_antigravity_binary,
)
lazy from py_agent.providers.google_ai.model import DEFAULT_MODELS, GoogleAIModel
lazy from py_agent.providers.google_ai.provider import GoogleAIProvider


def build_model(
    model_name: str,
    *,
    settings: ModelSettings | None = None,
    py_settings: PySettings | None = None,
) -> GoogleAIModel:
    """Construct a GoogleAIModel for `google-ai:<model_name>`."""
    provider = GoogleAIProvider(settings=py_settings)
    return GoogleAIModel(model_name, provider=provider, settings=settings)


__all__ = [
    "DEFAULT_MODELS",
    "PROVIDER_NAME",
    "AntigravityBinaryInfo",
    "GoogleAIModel",
    "GoogleAIProvider",
    "build_model",
    "has_antigravity_credentials",
    "login_interactive",
    "resolve_antigravity_binary",
]
