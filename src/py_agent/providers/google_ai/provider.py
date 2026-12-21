"""Pydantic AI Provider for Google Antigravity via Agent Client Protocol (ACP)."""

from pathlib import Path

from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.providers import Provider

from py_agent._shims.pydantic_ai_slim.private import lookup_context_window
from py_agent.config import PySettings
from py_agent.providers.google_ai.auth import (
    PROVIDER_NAME,
    AntigravityBinaryInfo,
    resolve_antigravity_binary,
)


class GoogleAIProvider(Provider[None]):
    """Provider driving Google Antigravity (`agy acp`) over ACP."""

    @property
    def name(self) -> str:
        """Return subscription prefix `google-ai` distinct from metered `google`."""
        return PROVIDER_NAME

    @property
    def canonical_system(self) -> str:
        """Return canonical system `google` for history and pricing lookup."""
        return "google"

    @property
    def base_url(self) -> str:
        """Return virtual ACP base URL for telemetry and StreamedResponse metadata."""
        return "acp://antigravity"

    @property
    def client(self) -> None:
        """Return None (transport is owned per session by AntigravityACPSession)."""
        return None

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        """Return Google ModelProfile adjusted for bridged MCP tool sessions."""
        base = google_model_profile(model_name)
        override = ModelProfile(
            supports_compaction_on_demand=False,
            supports_json_schema_output=False,
            supports_json_object_output=False,
            supports_tool_return_schema=False,
        )
        window = lookup_context_window("google", model_name)
        if window is not None:
            override["context_window"] = window
        return merge_profile(base, override)

    def __init__(
        self,
        *,
        cli_path: str | Path | None = None,
        disable_telemetry: bool | None = None,
        settings: PySettings | None = None,
    ) -> None:
        self._cli_path = cli_path
        self._settings = settings
        default_disable = settings.google_ai_disable_telemetry if settings is not None else True
        self._disable_telemetry = (
            default_disable if disable_telemetry is None else disable_telemetry
        )
        self._binary: AntigravityBinaryInfo | None = None

    @property
    def binary(self) -> AntigravityBinaryInfo:
        """Lazily resolve the Antigravity CLI binary."""
        if self._binary is None:
            self._binary = resolve_antigravity_binary(self._cli_path, settings=self._settings)
        return self._binary

    @property
    def disable_telemetry(self) -> bool:
        """Return whether `--disable-telemetry` is passed to `agy acp`."""
        return self._disable_telemetry
