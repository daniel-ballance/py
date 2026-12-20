"""Shared provider spelling for configuration, display and scoped model matching."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class ModelOverride(BaseModel):
    """Local budget used by the catalog and the agent for an exact model ID."""

    model_config = ConfigDict(extra="forbid", strict=True)
    context_window: int | None = Field(default=None, gt=0)


class ChatGPTOverride(ModelOverride):
    service_tier: Literal["default", "fast"]


class ClaudeOverride(ModelOverride):
    fast_mode: bool


type ModelSpec = Annotated[str, StringConstraints(pattern=r"^[^\s:*?\[\]]+:[^\s*?\[\]]+$")]
type ModelOverrides = dict[ModelSpec, ModelOverride | ChatGPTOverride | ClaudeOverride]


def provider_label(prefix: str) -> str:
    """Distinguish the ChatGPT subscription from OpenAI API usage."""
    return "chatgpt" if prefix == "openai-codex" else prefix


def canonical_provider(prefix: str) -> str:
    return "openai-codex" if prefix == "chatgpt" else prefix


_PRICE_PROVIDERS: dict[str, str] = {
    "openai-codex": "openai",
    "claude": "anthropic",
    "google-ai": "google",
    "x": "xai",
}


def price_provider(prefix: str) -> str:
    """Name the genai-prices provider whose public API rates apply to a subscription prefix."""
    return _PRICE_PROVIDERS.get(canonical_provider(prefix), prefix)


def is_subscription_model(spec: str) -> bool:
    """Whether a subscription, not per-token API billing, serves `PROVIDER[@PROFILE]:MODEL`."""
    return model_provider(spec) in _PRICE_PROVIDERS


def model_provider(spec: str) -> str:
    """Return the canonical provider of `PROVIDER[@PROFILE]:MODEL`, or an empty string."""
    head, sep, _ = spec.partition(":")
    return canonical_provider(head.partition("@")[0].strip().lower()) if sep else ""


def canonical_model_spec(spec: str) -> str:
    prefix, sep, name = spec.partition(":")
    if sep and prefix.lower() == "chatgpt":
        return f"{canonical_provider(prefix.lower())}:{name}"
    return spec


def canonical_overrides[T](overrides: dict[str, T]) -> dict[str, T]:
    """Merge aliases between layers, rejecting ambiguous duplicates in the same layer."""
    result: dict[str, T] = {}
    for spec, override in overrides.items():
        key = canonical_model_spec(spec)
        if key in result:
            msg = f"Duplicate overrides for {key}"
            raise ValueError(msg)
        result[key] = override
    return result
