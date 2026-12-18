"""Unit tests for the Py plugin registry and split core/interface contributions."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic_ai.capabilities import Capability

from py_agent.config import PySettings
from py_agent.plugins import (
    CoreCapability,
    PluginContext,
    PluginRegistry,
    SlashCommand,
    TuiContribution,
)


class SamplePlugin:
    """Minimal plugin contributing one core capability and one TUI slash command."""

    @property
    def name(self) -> str:
        return "sample"

    def core_capabilities(self, ctx: PluginContext) -> Sequence[CoreCapability]:
        return [Capability(id="sample-cap", instructions=f"Model: {ctx.settings.model}")]

    def interface_contribution(self, interface: str, _ctx: PluginContext) -> object | None:
        if interface != "tui":
            return None
        return TuiContribution(
            commands=(
                SlashCommand(
                    name="ping",
                    description="Respond with pong.",
                    handler=lambda _args: "pong",
                ),
            ),
        )


def test_plugin_registry_splits_core_and_interface_contributions(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path)
    ctx = PluginContext(settings=settings)
    registry = PluginRegistry([SamplePlugin()])

    assert registry.names == ("sample",)
    caps = registry.core_capabilities(ctx)
    assert len(caps) == 1
    tui_contribs = registry.interface_contributions("tui", ctx)
    assert len(tui_contribs) == 1
    assert isinstance(tui_contribs[0], TuiContribution)
    assert tui_contribs[0].commands[0].name == "ping"
    assert registry.interface_contributions("slack", ctx) == []


def test_plugin_registry_rejects_duplicate_names() -> None:
    registry = PluginRegistry([SamplePlugin()])
    with pytest.raises(ValueError, match="Duplicate plugin name: sample"):
        registry.register(SamplePlugin())
