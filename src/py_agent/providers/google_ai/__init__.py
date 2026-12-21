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
lazy from py_agent.providers.google_ai.launch import discard_warm, prewarm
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


def prewarm_backend(py_settings: PySettings) -> None:
    """Warm `agy acp` for whichever Google AI model prompts first."""
    prewarm(GoogleAIProvider(settings=py_settings))


async def close_prewarmed() -> None:
    """Stop warm processes that no session claimed."""
    await discard_warm()


__all__ = [
    "DEFAULT_MODELS",
    "PROVIDER_NAME",
    "AntigravityBinaryInfo",
    "GoogleAIModel",
    "GoogleAIProvider",
    "build_model",
    "close_prewarmed",
    "has_antigravity_credentials",
    "login_interactive",
    "prewarm_backend",
    "resolve_antigravity_binary",
]
