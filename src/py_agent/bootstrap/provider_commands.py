"""Discover enabled provider plugins before status checks and login."""

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

from py_agent.bootstrap.plugins import load_all_plugins
from py_agent.config import PySettings, load_settings
from py_agent.core.agent.providers import ProviderBindings
from py_agent.plugins import PluginRegistry
from py_agent.providers import PROVIDERS, check_provider_status, login_provider


def _providers(settings: PySettings, plugins: PluginRegistry | None = None) -> ProviderBindings:
    if plugins is None:
        plugins = PluginRegistry()
        load_all_plugins(plugins, settings)
    return ProviderBindings(settings, plugins)


def print_provider_statuses(
    settings: PySettings | None = None, plugins: PluginRegistry | None = None
) -> int:
    """Print installation and sign-in status for every subscription provider."""
    settings = settings or load_settings()
    providers = _providers(settings, plugins)
    for prefix, extension in providers.custom.items():
        state = extension.status() if extension.status is not None else "configured"
        print(f"{prefix:<14}\t{state}")
    for prefix, spec in PROVIDERS.items():
        if prefix not in providers.subscriptions:
            continue
        status = check_provider_status(prefix, settings=settings, verify_imports=True)
        if status.error is not None:
            state = f"error ({status.error})"
        elif not status.installed:
            state = f"not installed (uv sync --extra {spec.extra})"
        elif status.signed_in:
            suffix = f" ({status.source})" if status.source is not None else ""
            state = f"signed in{suffix}"
        else:
            state = "installed, not signed in"
        label = "chatgpt (openai-codex)" if prefix == "openai-codex" else prefix
        print(f"{label:<14}\t{state}\t{spec.display_name}")
    return 0


def run_login_subcommand(sub_argv: Sequence[str]) -> int:
    """Handle `py login <x|x@profile|claude|google-ai>`."""
    parser = argparse.ArgumentParser(
        prog="py login",
        description="Sign in to a Py subscription provider (x, claude, or google-ai).",
    )
    parser.add_argument("provider", help="Subscription provider: x, x@<profile>, claude, google-ai")
    parser.add_argument("-w", "--workspace", type=Path, default=None)
    args = parser.parse_args(list(sub_argv))
    settings = load_settings(workspace=args.workspace)
    providers = _providers(settings)
    prefix, _, profile = str(args.provider).partition("@")
    prefix = prefix.lower()
    if prefix in providers.custom and (login := providers.custom[prefix].login) is not None:
        summary = asyncio.run(login(profile or None))
    elif prefix in providers.subscriptions:
        summary = asyncio.run(login_provider(str(args.provider), settings=settings))
    else:
        msg = f"Unsupported login provider {prefix!r}. Check py providers."
        raise ValueError(msg)
    print(summary)
    return 0
