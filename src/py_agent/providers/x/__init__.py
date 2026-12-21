"""SpaceXSI / xAI Grok provider via The X Subscription (`x:<model>`)."""

lazy from pydantic_ai.settings import ModelSettings

from py_agent.config import PySettings
from py_agent.providers.x._account import PROVIDER_NAME, account_name
lazy from py_agent.providers.profiles import wire_reasoning_efforts
lazy from py_agent.providers.x.auth import (
    StoredXCredentialSource,
    XCredentials,
    XCredentialSource,
    XDeviceAuthorization,
    XOAuthFlow,
    login_interactive,
    refresh_credentials,
)
lazy from py_agent.providers.x.model import DEFAULT_MODELS, XModel
lazy from py_agent.providers.x.provider import XProvider


def build_model(
    model_name: str,
    *,
    profile: str | None = None,
    settings: ModelSettings | None = None,
    py_settings: PySettings | None = None,
    efforts: tuple[str, ...] | None = None,
) -> XModel:
    """Construct an XModel for `x[@<profile>]:<model_name>`.

    `efforts` are the reasoning levels the subscription reported for the model. Without them
    requests snap to the levels Pydantic AI's Grok profile lists, which omit newer ones.
    """
    provider = XProvider(profile=profile, settings=py_settings)
    accepted = None if efforts is None else wire_reasoning_efforts(efforts)
    return XModel(model_name, provider=provider, profile=accepted, settings=settings)


__all__ = [
    "DEFAULT_MODELS",
    "PROVIDER_NAME",
    "StoredXCredentialSource",
    "XCredentialSource",
    "XCredentials",
    "XDeviceAuthorization",
    "XModel",
    "XOAuthFlow",
    "XProvider",
    "account_name",
    "build_model",
    "login_interactive",
    "refresh_credentials",
]
