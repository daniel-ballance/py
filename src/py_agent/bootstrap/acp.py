"""Create a Py runtime only once the ACP client has supplied a workspace."""

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

lazy from acp import RequestError
lazy from pydantic_ai.exceptions import UserError

from py_agent.bootstrap.gc_policy import finish_startup
from py_agent.config import McpServerConfig, PySettings
from py_agent.config.providers import canonical_provider, model_provider, provider_label
from py_agent.plugins import PluginRegistry, register_builtin_plugins
from py_agent.protocol import AgentRuntime, SessionSummary
lazy from py_agent.core.session import LocalRuntime, list_persisted_sessions_readonly
lazy from py_agent.interfaces.acp import serve
lazy from py_agent.providers.catalog import SUBSCRIPTION_MODELS
lazy from py_agent.providers.metadata import model_id
lazy from py_agent.providers.registry import close_prewarmed, prewarm_model
lazy from py_agent.telemetry import TelemetryUnavailableError, configure_telemetry


def scope_to_provider(settings: PySettings, provider: str) -> PySettings:
    """Run one subscription provider: pick its default model and skip the others' discovery.

    The configured model wins when it belongs to the provider, then the first matching
    `scoped_models` entry, then the provider's first built-in model.
    """
    prefix = canonical_provider(provider)
    model = next(
        (
            spec
            for spec in (settings.model, *settings.scoped_models)
            if model_provider(spec) == prefix
        ),
        f"{prefix}:{model_id(SUBSCRIPTION_MODELS[prefix][0])}",
    )
    others = (provider_label(name) for name in SUBSCRIPTION_MODELS if name != prefix)
    disabled = tuple(dict.fromkeys((*settings.disabled_plugins, *others)))
    return settings.model_copy(update={"model": model, "disabled_plugins": disabled})


@dataclass
class AcpHost:
    args: argparse.Namespace
    build_settings: Callable[..., PySettings]
    prewarmed: bool = False

    @property
    def provider(self) -> str | None:
        provider = getattr(self.args, "provider", None)
        return provider if isinstance(provider, str) else None

    def _settings(self, cwd: Path, plugins: PluginRegistry | None = None) -> PySettings:
        local = argparse.Namespace(**vars(self.args))
        local.workspace = cwd
        return self.build_settings(local, plugins=plugins)

    def prewarm(self) -> None:
        """Start the configured model's backend now: a client opens a session to prompt it.

        Settings are read for the launch directory. A session elsewhere that configures the
        backend differently starts its own, and the unused one is stopped at shutdown.
        """
        with contextlib.suppress(OSError, ValueError, UserError):
            settings = self._settings((self.args.workspace or Path.cwd()).resolve())
            self.prewarmed = prewarm_model(settings)

    async def list_sessions(self, cwd: Path) -> list[SessionSummary]:
        return await list_persisted_sessions_readonly(self._settings(cwd))

    def runtime(self, cwd: Path, servers: dict[str, McpServerConfig]) -> AgentRuntime:
        plugins = PluginRegistry()
        settings = self._settings(cwd, plugins)
        if servers and not settings.no_plugins and "mcp" not in settings.disabled_plugins:
            configured = settings.mcp_servers if "mcp" in plugins.names else {}
            if settings.mcp_servers.keys() & servers.keys():
                raise RequestError(
                    -32602, "An ACP server conflicts with a configured Py MCP server."
                )
            register_builtin_plugins(plugins, ["mcp"])
            settings = settings.model_copy(update={"mcp_servers": {**configured, **servers}})
            plugins.settings = settings
        try:
            configure_telemetry(settings)
        except TelemetryUnavailableError as exc:
            raise RequestError(-32602, str(exc)) from exc
        try:
            runtime = LocalRuntime(settings, plugins=plugins, allow_self_reload=False)
        except UserError as exc:
            detail = str(exc).lower()
            if "codex login" in detail:
                raise RequestError(
                    -32000, "Run `codex login` on the Py host, then reconnect."
                ) from exc
            if any(
                term in detail for term in ("credential", "api_key", "api key", "sign in", "login")
            ):
                raise RequestError(
                    -32000, "Sign in to the configured model provider on the Py host."
                ) from exc
            raise RequestError(
                -32602, "Check the Py model configuration and installed providers."
            ) from exc
        runtime.catalog.provider = self.provider
        finish_startup()
        return runtime


def run_acp_command(
    args: argparse.Namespace, build_settings: Callable[..., PySettings], version: str
) -> int:
    if find_spec("acp") is None or find_spec("fastmcp") is None:
        print("Install Py's acp extra or run `uv run --extra acp py acp`.", file=sys.stderr)
        return 1
    asyncio.run(_serve(AcpHost(args, build_settings), version))
    return 0


def _load_server() -> None:
    """Import the ACP server on a worker thread, so a warm start's handshake is not held up."""
    _ = serve


async def _serve(host: AcpHost, version: str) -> None:
    host.prewarm()
    try:
        await asyncio.to_thread(_load_server)
        await serve(host, version=version, workspace=host.args.workspace)
    finally:
        if host.prewarmed:
            await close_prewarmed()
