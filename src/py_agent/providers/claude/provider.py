"""Pydantic AI Provider for Anthropic Claude subscriptions via Claude Agent SDK."""

from pathlib import Path

from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.providers import Provider

from py_agent._shims.pydantic_ai_slim.private import lookup_context_window
from py_agent.config import PySettings
from py_agent.config.providers import ClaudeOverride
from py_agent.providers.claude.auth import (
    PROVIDER_NAME,
    ClaudeBinaryInfo,
    resolve_claude_binary,
)


class ClaudeProvider(Provider[None]):
    """Provider wrapping an authenticated Claude Code CLI via claude-agent-sdk."""

    @property
    def name(self) -> str:
        """Return subscription prefix `claude` distinct from metered `anthropic`."""
        return PROVIDER_NAME

    @property
    def canonical_system(self) -> str:
        """Return canonical system `anthropic` for history and pricing lookup."""
        return "anthropic"

    @property
    def base_url(self) -> str:
        """Return virtual base URL for telemetry and StreamedResponse metadata."""
        return "claude-code://local"

    @property
    def client(self) -> None:
        """Return None (transport is owned per session by ClaudeSDKClient)."""
        return None

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        """Return Anthropic ModelProfile adjusted for bridged MCP tool sessions."""
        base = anthropic_model_profile(model_name)
        override = ModelProfile(
            supports_compaction_on_demand=False,
            supports_json_schema_output=False,
            supports_json_object_output=False,
            supports_tool_return_schema=False,
            tool_deferral_mode=None,
        )
        window = lookup_context_window("anthropic", model_name)
        if window is not None:
            override["context_window"] = window
        return merge_profile(base, override)

    def __init__(
        self,
        *,
        cli_path: str | Path | None = None,
        settings: PySettings | None = None,
    ) -> None:
        self._cli_path = cli_path
        self._settings = settings
        self._binary: ClaudeBinaryInfo | None = None

    def fast_mode(self, model_name: str) -> bool | None:
        if self._settings is None:
            return None
        override = self._settings.model_overrides.get(f"claude:{model_name}")
        return override.fast_mode if isinstance(override, ClaudeOverride) else None

    @property
    def binary(self) -> ClaudeBinaryInfo:
        """Lazily resolve the Claude Code CLI binary."""
        if self._binary is None:
            self._binary = resolve_claude_binary(self._cli_path, settings=self._settings)
        return self._binary
