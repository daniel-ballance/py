"""Registry, lazy resolution, status inspection, and login for Py subscription providers."""

from dataclasses import dataclass

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings, merge_model_settings
lazy import acp
lazy import claude_agent_sdk
lazy import fastmcp
lazy import openai
lazy from pydantic_ai.models.openai import OpenAIResponsesModelSettings
lazy from pydantic_ai.models.openai_codex import OpenAICodexModel

from py_agent._shims.pydantic_ai_slim.private import build_anthropic_5_6_model
from py_agent._shims.python_stdlib.optional_packages import has_top_level_package
from py_agent.config import PySettings
from py_agent.config.providers import ChatGPTOverride, canonical_model_spec, canonical_provider
from py_agent.providers._storage import JsonCredentialStore
from py_agent.providers.profiles import codex_max_effort_profile
lazy from py_agent.providers.claude import build_model as build_claude_model
lazy from py_agent.providers.claude import (
    is_claude_authenticated,
    resolve_claude_binary,
)
lazy from py_agent.providers.claude import login_interactive as claude_login
lazy from py_agent.providers.codex import codex_auth_file, codex_provider
lazy from py_agent.providers.google_ai import build_model as build_google_ai_model
lazy from py_agent.providers.google_ai import close_prewarmed as close_google_ai_prewarmed
lazy from py_agent.providers.google_ai import (
    has_antigravity_credentials,
    resolve_antigravity_binary,
)
lazy from py_agent.providers.google_ai import login_interactive as google_ai_login
lazy from py_agent.providers.google_ai import prewarm_backend as prewarm_google_ai
lazy from py_agent.providers.x import account_name as x_account_name
lazy from py_agent.providers.x import build_model as build_x_model
lazy from py_agent.providers.x import login_interactive as x_login


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """Metadata describing one subscription provider prefix and optional dependency extra."""

    prefix: str
    display_name: str
    extra: str | None
    summary: str
    supports_profiles: bool = False


@dataclass(frozen=True, slots=True)
class ProviderStatus:
    """Installation and authentication state for a subscription provider."""

    prefix: str
    installed: bool
    signed_in: bool
    source: str | None = None
    error: str | None = None


PROVIDERS: dict[str, ProviderSpec] = {
    "openai-codex": ProviderSpec(
        prefix="openai-codex",
        display_name="OpenAI Codex (ChatGPT)",
        extra=None,
        summary="OpenAI ChatGPT Pro/Plus subscription via built-in Pydantic AI Codex backend",
    ),
    "claude": ProviderSpec(
        prefix="claude",
        display_name="Claude",
        extra="claude",
        summary="Anthropic Claude subscription via Claude Agent SDK + FastMCP",
    ),
    "x": ProviderSpec(
        prefix="x",
        display_name="xAI (The X Subscription)",
        extra="x",
        summary="SpaceXSI / xAI Grok models via The X Subscription (OAuth)",
        supports_profiles=True,
    ),
    "google-ai": ProviderSpec(
        prefix="google-ai",
        display_name="Google AI Ultra (ACP)",
        extra="google-ai",
        summary="Google Antigravity via ACP + FastMCP",
    ),
}
CUSTOM_SUBSCRIPTION_PREFIXES: frozenset[str] = frozenset({"claude", "x", "google-ai"})


def parse_provider_model(model_ref: str) -> tuple[str, str | None, str] | None:
    """Parse `PROVIDER[@PROFILE]:MODEL` into `(provider, profile, model_name)`."""
    if ":" not in model_ref:
        return None
    head, _, model_name = model_ref.partition(":")
    if len(head.strip()) == 0 or len(model_name.strip()) == 0:
        return None
    provider, sep, profile = head.strip().partition("@")
    clean_profile = profile.strip() if sep and len(profile.strip()) > 0 else None
    prefix = provider.lower()
    return canonical_provider(prefix), clean_profile, model_name.strip()


def prewarm_model(settings: PySettings) -> bool:
    """Start the configured model's backend ahead of its first request, where that pays."""
    parsed = parse_provider_model(settings.model)
    if parsed is None or parsed[0] != "google-ai":
        return False
    prewarm_google_ai(settings)
    return True


async def close_prewarmed() -> None:
    """Stop backends that `prewarm_model` started and no request used."""
    await close_google_ai_prewarmed()


def is_custom_subscription_model(model_ref: str) -> bool:
    """Return True when model_ref uses one of Py's custom subscription prefixes."""
    parsed = parse_provider_model(model_ref)
    return parsed is not None and parsed[0] in CUSTOM_SUBSCRIPTION_PREFIXES


def _codex_model(
    name: str, py_settings: PySettings, settings: ModelSettings | None
) -> Model | None:
    """Build Codex eagerly only when it needs options the lazy `openai-codex:` spec cannot carry.

    Without credentials it cannot be built, and the lazy spec reports the missing sign-in when
    a turn runs. A configured backend URL always builds eagerly, so a turn never bypasses it.
    """
    option = py_settings.model_overrides.get(f"openai-codex:{name}")
    profile = codex_max_effort_profile(name)
    base_url = py_settings.openai_codex_base_url
    if isinstance(option, ChatGPTOverride) and option.service_tier == "fast":
        fast = OpenAIResponsesModelSettings(openai_service_tier="priority")
        settings = merge_model_settings(fast, settings)
    elif base_url is None:
        if profile.get("openai_responses_supports_max_reasoning_effort") is not True:
            return None
        try:
            return OpenAICodexModel(name, profile=profile, settings=settings)
        except UserError:
            return None
    provider = codex_provider(base_url)
    return OpenAICodexModel(name, provider=provider, profile=profile, settings=settings)


def resolve_model(
    model_ref: Model | str,
    *,
    settings: ModelSettings | None = None,
    py_settings: PySettings | None = None,
    efforts: tuple[str, ...] | None = None,
) -> Model | str:
    """Resolve subscription adapters while preserving lazy Pydantic AI defaults.

    `efforts` are the reasoning levels live discovery reported, for backends whose requests
    would otherwise be limited to a static profile.
    """
    if not isinstance(model_ref, str):
        return model_ref
    parsed = parse_provider_model(model_ref)
    if parsed is not None:
        eager: Model | None = None
        if parsed[0] == "openai-codex" and py_settings:
            eager = _codex_model(parsed[2], py_settings, settings)
        elif parsed[0] == "anthropic":
            eager = build_anthropic_5_6_model(parsed[2], settings=settings)
        if eager is not None:
            return eager
    if parsed is None or parsed[0] not in CUSTOM_SUBSCRIPTION_PREFIXES:
        return canonical_model_spec(model_ref)
    prefix, profile, model_name = parsed
    spec = PROVIDERS[prefix]
    _require_extra(spec)
    try:
        if prefix == "x":
            return build_x_model(
                model_name,
                profile=profile,
                settings=settings,
                py_settings=py_settings,
                efforts=efforts,
            )
        if prefix == "claude":
            return build_claude_model(
                model_name, settings=settings, py_settings=py_settings, efforts=efforts
            )
        return build_google_ai_model(model_name, settings=settings, py_settings=py_settings)
    except ImportError as exc:
        raise _provider_import_error(spec, exc) from exc


def _check_codex_status() -> ProviderStatus:
    auth_file = codex_auth_file()
    signed_in = auth_file.is_file()
    return ProviderStatus(
        prefix="openai-codex",
        installed=True,
        signed_in=signed_in,
        source=str(auth_file) if signed_in else None,
    )


_EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "x": ("openai",),
    "claude": ("claude_agent_sdk", "fastmcp"),
    "google-ai": ("acp", "fastmcp"),
}


def _has_extra(prefix: str) -> bool:
    packages = _EXTRA_PACKAGES.get(prefix)
    return packages is not None and all(has_top_level_package(name) for name in packages)


def _require_extra(spec: ProviderSpec, *, for_login: bool = False) -> None:
    """Check dependencies before starting a provider CLI or constructing a lazy adapter."""
    if _has_extra(spec.prefix):
        return
    if for_login:
        msg = f"Missing `{spec.extra}` extra. Run `uv sync --extra {spec.extra}` first."
    else:
        msg = (
            f"Provider `{spec.prefix}` requires optional dependencies. "
            f"Install them with: uv sync --extra {spec.extra}"
        )
    raise UserError(msg)


def _verify_imports(prefix: str) -> None:
    """Only explicit diagnostics and login need to load every SDK for this provider."""
    if prefix == "x":
        _ = openai.__name__
    elif prefix == "claude":
        _ = (claude_agent_sdk.__name__, fastmcp.__name__)
    elif prefix == "google-ai":
        _ = (acp.__name__, fastmcp.__name__)


def _provider_import_error(spec: ProviderSpec, exc: ImportError) -> UserError:
    msg = (
        f"Provider `{spec.prefix}` failed to import ({exc}). "
        f"Reinstall optional dependencies with: uv sync --extra {spec.extra}"
    )
    return UserError(msg)


def _check_x_status(store: JsonCredentialStore) -> ProviderStatus:
    signed_in = store.has(x_account_name())
    return ProviderStatus(prefix="x", installed=True, signed_in=signed_in)


def _check_claude_status(settings: PySettings | None) -> ProviderStatus:
    try:
        binary = resolve_claude_binary(settings=settings)
        signed_in = is_claude_authenticated(cli_path=binary.path, settings=settings)
    except UserError as exc:
        return ProviderStatus(prefix="claude", installed=True, signed_in=False, error=str(exc))
    return ProviderStatus(
        prefix="claude", installed=True, signed_in=signed_in, source=binary.source
    )


def _check_google_ai_status(settings: PySettings | None) -> ProviderStatus:
    try:
        binary = resolve_antigravity_binary(settings=settings)
        signed_in = has_antigravity_credentials(cli_path=binary.path, settings=settings)
    except UserError as exc:
        return ProviderStatus(prefix="google-ai", installed=True, signed_in=False, error=str(exc))
    return ProviderStatus(
        prefix="google-ai", installed=True, signed_in=signed_in, source=binary.source
    )


def check_provider_status(
    prefix: str,
    *,
    settings: PySettings | None = None,
    store: JsonCredentialStore | None = None,
    verify_imports: bool = False,
) -> ProviderStatus:
    """Inspect install and sign-in status for one subscription provider lazily."""
    if prefix == "openai-codex":
        return _check_codex_status()
    if not _has_extra(prefix):
        return ProviderStatus(prefix=prefix, installed=False, signed_in=False)
    if verify_imports:
        try:
            _verify_imports(prefix)
        except ImportError as exc:
            error = str(_provider_import_error(PROVIDERS[prefix], exc))
            return ProviderStatus(prefix=prefix, installed=True, signed_in=False, error=error)
    if prefix == "x":
        return _check_x_status(store or JsonCredentialStore())
    if prefix == "claude":
        return _check_claude_status(settings)
    return _check_google_ai_status(settings)


async def login_provider(
    target: str,
    *,
    settings: PySettings | None = None,
    store: JsonCredentialStore | None = None,
) -> str:
    """Run interactive login for `x`, `x@profile`, `claude`, or `google-ai`."""
    prefix, sep, raw_profile = target.strip().partition("@")
    key = prefix.lower()
    profile = raw_profile.strip() if sep and len(raw_profile.strip()) > 0 else None
    spec = PROVIDERS.get(key)
    if spec is None or key not in CUSTOM_SUBSCRIPTION_PREFIXES:
        supported = ", ".join(sorted(CUSTOM_SUBSCRIPTION_PREFIXES))
        msg = f"Unsupported login provider {target!r}. Supported: {supported}."
        raise UserError(msg)
    _require_extra(spec, for_login=True)
    try:
        _verify_imports(key)
        if key == "x":
            return await x_login(profile=profile, store=store, settings=settings)
        if key == "claude":
            return await claude_login(settings=settings)
        return await google_ai_login(settings=settings)
    except ImportError as exc:
        raise _provider_import_error(spec, exc) from exc
