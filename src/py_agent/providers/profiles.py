"""OpenAI model profiles, corrected where Pydantic AI's defaults lose reasoning levels."""

from typing import get_args

from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.profiles.openai import (
    OpenAIModelProfile,
    OpenAIReasoningEffort,
    openai_model_profile,
)
from pydantic_ai.profiles.openai_codex import openai_codex_model_profile
lazy from pydantic_ai.providers.openai import OpenAIProvider


def openai_api_model_profile(model_name: str) -> ModelProfile | None:
    """Profile the first-party OpenAI API serves, including the flags only its provider sets."""
    return OpenAIProvider.model_profile(model_name)


def codex_max_effort_profile(model_name: str) -> OpenAIModelProfile:
    """Let Codex send `max` wherever the OpenAI Responses API accepts it for the model.

    Pydantic AI disables `max` for the whole Codex backend and silently sends `xhigh` instead.
    The backend lists and accepts `max` (verified live 2026-12-19 on `gpt-6.3-astra`).
    """
    return OpenAIModelProfile(
        openai_responses_supports_max_reasoning_effort=_api_accepts_max_effort(model_name)
    )


def _api_accepts_max_effort(model_name: str) -> bool:
    """Whether the first-party API takes `max`, without importing the OpenAI SDK to ask.

    `OpenAIProvider.model_profile` sets the flag for the models with explicit prompt-cache
    breakpoints. The family profile carries that fact and needs no SDK, so listing a Codex
    model's reasoning levels in a Claude or Gemini session stays an import-free lookup.
    """
    family = openai_model_profile(model_name) or ModelProfile()
    return bool(family.get("openai_supports_prompt_cache_breakpoints", False))


def codex_model_profile(model_name: str) -> ModelProfile:
    """Codex subscription profile with the corrected `max` effort flag."""
    return merge_profile(
        openai_codex_model_profile(model_name), codex_max_effort_profile(model_name)
    )


def wire_reasoning_efforts(reported: tuple[str, ...]) -> OpenAIModelProfile | None:
    """Accept the levels a Responses-dialect backend reported instead of its static profile's."""
    wanted = {"none" if level == "off" else level for level in reported}
    efforts = frozenset(level for level in get_args(OpenAIReasoningEffort) if level in wanted)
    return OpenAIModelProfile(openai_reasoning_efforts=efforts) if efforts else None
