"""Normalize the subset of subscription discovery data Py can display or use."""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from py_agent.config import PySettings
from py_agent.config.providers import (
    ChatGPTOverride,
    ClaudeOverride,
    ModelOverride,
    canonical_model_spec,
)


class DiscoveredModel(BaseModel):
    """A catalog snapshot. Reported availability never grants access to a feature.

    `efforts` is `None` when the provider did not report reasoning levels, and empty when the
    model offers none.
    """

    model_config = ConfigDict(frozen=True, strict=True)
    id: str
    context_window: int | None = Field(default=None, gt=0)
    max_context_window: int | None = Field(default=None, gt=0)
    efforts: tuple[str, ...] | None = None
    fast_supported: bool | None = None
    daybreak_available: bool | None = None


type ModelListing = str | DiscoveredModel


def model_id(item: ModelListing) -> str:
    return item if isinstance(item, str) else item.id


def configured_fast(option: ModelOverride | None) -> bool:
    if isinstance(option, ChatGPTOverride):
        return option.service_tier == "fast"
    return isinstance(option, ClaudeOverride) and option.fast_mode


def _positive(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def reported_efforts(values: object) -> tuple[str, ...] | None:
    """Normalize a provider's effort list, keeping "not reported" distinct from "none"."""
    if not isinstance(values, (list, tuple)):
        return None
    levels = [v.get("effort") if isinstance(v, dict) else v for v in values]
    return tuple(dict.fromkeys("off" if v == "none" else v for v in levels if isinstance(v, str)))


def _fast(item: dict[str, object]) -> bool | None:
    tiers = item.get("service_tiers")
    speeds = item.get("additional_speed_tiers")
    if isinstance(speeds, list) and "fast" in speeds:
        return True
    if isinstance(tiers, list):
        return any(isinstance(t, dict) and t.get("id") == "priority" for t in tiers)
    return False if isinstance(speeds, list) else None


def _daybreak(programs: object) -> bool | None:
    if not isinstance(programs, dict) or not isinstance(programs.get("cyber"), list):
        return None
    return any(
        name in ("daybreak_blue", "daybreak_red", "daybreakBlue", "daybreakRed")
        for name in programs["cyber"]
    )


class _CodexModelsPayload(BaseModel):
    models: list[dict[str, object]] = Field(default_factory=list)


def parse_codex_models_payload(raw: bytes | str) -> list[DiscoveredModel]:
    """Keep only visible models and normalized metadata, never the full server payload."""
    try:
        parsed = _CodexModelsPayload.model_validate_json(raw)
    except ValidationError:
        return []
    found: dict[str, DiscoveredModel] = {}
    for item in parsed.models:
        slug = item.get("slug")
        if not isinstance(slug, str) or item.get("visibility") not in (None, "list"):
            continue
        if (name := slug.strip()) and name not in found:
            found[name] = DiscoveredModel(
                id=name,
                context_window=_positive(item.get("context_window")),
                max_context_window=_positive(item.get("max_context_window")),
                efforts=reported_efforts(item.get("supported_reasoning_levels")),
                fast_supported=_fast(item),
                daybreak_available=_daybreak(item.get("available_access_programs")),
            )
    return list(found.values())


def parse_claude_models_payload(server_info: object) -> list[DiscoveredModel]:
    """Resolve Claude Code aliases to one row per canonical model.

    A model without effort levels still thinks on a token budget, so its levels stay unreported
    and come from its profile.
    """
    if not isinstance(server_info, Mapping) or not isinstance(server_info.get("models"), list):
        return []
    found: dict[str, DiscoveredModel] = {}
    for entry in server_info["models"]:
        item = entry if isinstance(entry, Mapping) else {"id": entry}
        slug = item.get("resolvedModel") or item.get("value") or item.get("id")
        if not isinstance(slug, str) or not slug.strip().startswith("claude-"):
            continue
        name = slug.strip()
        efforts = reported_efforts(item.get("supportedEffortLevels"))
        can_stop = item.get("supportsThinkingOff") is True
        if efforts is not None and can_stop and "off" not in efforts:
            efforts = ("off", *efforts)
        fast = item.get("supportsFastMode")
        found.setdefault(
            name,
            DiscoveredModel(
                id=name,
                efforts=efforts,
                fast_supported=fast if isinstance(fast, bool) else None,
            ),
        )
    return list(found.values())


def with_speed(settings: PySettings, spec: str, *, fast: bool) -> PySettings:
    """Apply the session choice only to this model, preserving its configured token budget."""
    key = canonical_model_spec(spec)
    window = settings.context_window(key)
    option: ModelOverride
    if key.startswith("openai-codex:"):
        option = ChatGPTOverride(context_window=window, service_tier="fast" if fast else "default")
    elif key.startswith("claude:"):
        option = ClaudeOverride(context_window=window, fast_mode=fast)
    else:
        msg = f"{spec} does not support speed selection."
        raise ValueError(msg)
    return settings.model_copy(
        update={"model_overrides": {**settings.model_overrides, key: option}}
    )
