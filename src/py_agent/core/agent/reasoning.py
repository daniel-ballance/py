"""Model-aware reasoning effort resolution backed by Pydantic AI's provider ModelProfiles."""

from collections.abc import Callable

from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.profiles.cohere import cohere_model_profile
from pydantic_ai.profiles.deepseek import deepseek_model_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.profiles.grok import grok_model_profile
from pydantic_ai.profiles.groq import groq_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.openai_chatgpt import openai_chatgpt_model_profile
from pydantic_ai.profiles.qwen import qwen_model_profile

from py_agent.config import ReasoningEffort
from py_agent.config.providers import canonical_provider
from py_agent.providers.profiles import codex_model_profile, openai_api_model_profile

ALL_REASONING_LABELS: tuple[str, ...] = (
    "off",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
DEFAULT_REASONING_LABELS: tuple[str, ...] = ("off", "low", "medium", "high")

type _ProfileResolver = Callable[[str], ModelProfile | None]

_PROVIDER_PROFILES: dict[str, _ProfileResolver] = {
    "anthropic": anthropic_model_profile,
    "claude": anthropic_model_profile,
    "cohere": cohere_model_profile,
    "deepseek": deepseek_model_profile,
    "google": google_model_profile,
    "google-ai": google_model_profile,
    "google-gla": google_model_profile,
    "google-vertex": google_model_profile,
    "grok": grok_model_profile,
    "groq": groq_model_profile,
    "mistral": mistral_model_profile,
    "openai": openai_api_model_profile,
    "openai-chat": openai_api_model_profile,
    "openai-chatgpt": openai_chatgpt_model_profile,
    "openai-codex": codex_model_profile,
    "openai-responses": openai_api_model_profile,
    "qwen": qwen_model_profile,
    "x": grok_model_profile,
    "xai": grok_model_profile,
}

_OPENAI_PROVIDERS = frozenset(
    {"openai", "openai-chat", "openai-chatgpt", "openai-codex", "openai-responses"}
)
_ANTHROPIC_PROVIDERS = frozenset({"anthropic", "claude"})
_GOOGLE_PROVIDERS = frozenset({"google", "google-ai", "google-gla", "google-vertex"})
_GROK_PROVIDERS = frozenset({"grok", "x", "xai"})


def split_model_spec(model_spec: str) -> tuple[str, str]:
    """Split a `provider[@profile]:model_name` string into `(provider, model_name)`."""
    if ":" not in model_spec:
        return "", model_spec.strip()
    head, name = model_spec.split(":", maxsplit=1)
    provider = head.split("@", maxsplit=1)[0].strip().lower()
    return canonical_provider(provider), name.strip()


def resolve_model_profile(model_spec: str) -> ModelProfile | None:
    """Resolve the Pydantic AI ModelProfile for a `provider:model` spec without API keys."""
    provider, model_name = split_model_spec(model_spec)
    resolver = _PROVIDER_PROFILES.get(provider)
    if resolver is None or len(model_name) == 0:
        return None
    return resolver(model_name)


def _openai_supported_levels(provider: str, profile: ModelProfile) -> tuple[str, ...]:
    supports_max = bool(
        profile.get("openai_chat_supports_max_reasoning_effort", False)
        if provider == "openai-chat"
        else profile.get("openai_responses_supports_max_reasoning_effort", False)
    )
    efforts = profile.get("openai_reasoning_efforts")
    if isinstance(efforts, (frozenset, set, tuple, list)):
        labels: set[str] = set()
        for item in efforts:
            if item == "none":
                labels.add("off")
            elif item == "max" and not supports_max:
                continue
            elif isinstance(item, str) and item in ALL_REASONING_LABELS:
                labels.add(item)
        if not profile.get("thinking_always_enabled", False) and profile.get(
            "openai_supports_reasoning_effort_none", False
        ):
            labels.add("off")
        return tuple(lbl for lbl in ALL_REASONING_LABELS if lbl in labels)

    levels: list[str] = []
    if not profile.get("thinking_always_enabled", False):
        levels.append("off")
    if profile.get("openai_supports_minimal_reasoning_effort", True):
        levels.append("minimal")
    levels.extend(["low", "medium", "high", "xhigh"])
    if supports_max:
        levels.append("max")
    return tuple(levels)


def _anthropic_supported_levels(profile: ModelProfile) -> tuple[str, ...]:
    levels: list[str] = []
    if not profile.get("thinking_always_enabled", False):
        levels.append("off")
    if profile.get("anthropic_supports_effort", False):
        levels.extend(["low", "medium", "high"])
        if profile.get("anthropic_supports_xhigh_effort", False):
            levels.append("xhigh")
        if profile.get("anthropic_supports_max_effort", True):
            levels.append("max")
        return tuple(levels)
    levels.extend(["minimal", "low", "medium", "high", "xhigh"])
    return tuple(levels)


def _google_supported_levels(profile: ModelProfile) -> tuple[str, ...]:
    levels: list[str] = []
    if not profile.get("thinking_always_enabled", False):
        levels.append("off")
    declared = profile.get("google_thinking_levels")
    if isinstance(declared, (frozenset, set, tuple, list)):
        names = {str(item).lower() for item in declared}
        return (*levels, *(lbl for lbl in ALL_REASONING_LABELS if lbl in names))
    if profile.get("google_supports_minimal_thinking_level", True):
        levels.append("minimal")
    levels.extend(["low", "medium", "high"])
    if not profile.get("google_supports_thinking_level", False):
        levels.append("xhigh")
    return tuple(levels)


def _grok_supported_levels(profile: ModelProfile) -> tuple[str, ...]:
    efforts = profile.get("grok_reasoning_efforts")
    if isinstance(efforts, (frozenset, set, tuple, list)):
        labels: set[str] = set()
        for item in efforts:
            if item == "none":
                labels.add("off")
            elif isinstance(item, str) and item in ALL_REASONING_LABELS:
                labels.add(item)
        if not profile.get("thinking_always_enabled", False):
            labels.add("off")
        return tuple(lbl for lbl in ALL_REASONING_LABELS if lbl in labels)
    return ("off", "low", "medium", "high")


def supported_reasoning_levels(model_spec: str) -> tuple[str, ...]:
    """Return ordered reasoning effort labels actually accepted by `model_spec`."""
    provider, _ = split_model_spec(model_spec)
    profile = resolve_model_profile(model_spec)
    if profile is None:
        return DEFAULT_REASONING_LABELS
    if not profile.get("supports_thinking", False):
        return ()
    if provider in _OPENAI_PROVIDERS:
        result = _openai_supported_levels(provider, profile)
    elif provider in _ANTHROPIC_PROVIDERS:
        result = _anthropic_supported_levels(profile)
    elif provider in _GOOGLE_PROVIDERS:
        result = _google_supported_levels(profile)
    elif provider in _GROK_PROVIDERS:
        result = _grok_supported_levels(profile)
    else:
        levels = ["off"] if not profile.get("thinking_always_enabled", False) else []
        result = (*levels, "low", "medium", "high")
    return result


_LABEL_TO_EFFORT: dict[str, ReasoningEffort] = {
    "off": False,
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}


def label_to_reasoning_level(label: str) -> ReasoningEffort | None:
    """Convert a reasoning label string into a ReasoningEffort, or None if invalid."""
    return _LABEL_TO_EFFORT.get(label.strip().lower())


def reasoning_level_to_label(level: ReasoningEffort) -> str:
    """Format a ReasoningEffort as its user-facing label."""
    if level is False:
        return "off"
    if level is True:
        return "medium"
    return level


def order_reasoning_levels(reported: tuple[str, ...]) -> tuple[str, ...]:
    """Keep the levels Py can request, lowest first."""
    return tuple(lbl for lbl in ALL_REASONING_LABELS if lbl in reported)


def clamp_reasoning_for_model(model_spec: str, requested_label: str) -> str:
    """Clamp a requested reasoning label to the nearest level supported by `model_spec`."""
    return clamp_reasoning_to_levels(supported_reasoning_levels(model_spec), requested_label)


def clamp_reasoning_to_levels(supported: tuple[str, ...], requested_label: str) -> str:
    """Clamp a requested reasoning label to the nearest of the `supported` levels."""
    if len(supported) == 0:
        return "off"
    cleaned = requested_label.strip().lower()
    if cleaned in supported:
        return cleaned
    if cleaned not in ALL_REASONING_LABELS:
        return supported[0]
    req_idx = ALL_REASONING_LABELS.index(cleaned)
    return min(supported, key=lambda cand: abs(ALL_REASONING_LABELS.index(cand) - req_idx))
