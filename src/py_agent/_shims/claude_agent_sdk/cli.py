"""SHIM(claude-agent-sdk): Locate bundled CLI, mask API key env vars, and build SDK options.

Locating the bundled Claude CLI without importing `claude_agent_sdk` relies on its internal
`_bundled/` package layout, ClaudeAgentOptions merges options.env on top of os.environ instead
of unsetting keys, and ClaudeAgentOptions fields use narrow TypedDict unions requiring a
boundary builder for dynamic system_prompt/mcp_servers/effort/thinking.

Remove when: review-by: 2027-06-01
"""

import json
import os
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast

lazy from claude_agent_sdk import ClaudeAgentOptions

CLAUDE_API_KEY_ENV_VARS: tuple[str, ...] = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


@dataclass(frozen=True, slots=True)
class ClaudeOptionsSpec:
    """Typed parameters used to construct stripped-down ClaudeAgentOptions."""

    model: str
    cli_path: Path
    native_tools: tuple[str, ...]
    system_prompt: str | dict[str, str]
    mcp_prefix: str
    server_name: str
    mcp_http_config: dict[str, object]
    effort: str | None
    thinking: dict[str, object] | None
    fast_mode: bool | None = None
    resume: str | None = None
    resume_at: str | None = None
    fork: bool = False
    cwd: str | None = None


def find_bundled_claude_cli() -> Path | None:
    """Locate the Claude Code binary bundled inside claude-agent-sdk without importing it."""
    try:
        spec = find_spec("claude_agent_sdk")
    except ImportError, ValueError:
        return None
    if spec is None or spec.submodule_search_locations is None:
        return None
    cli_name = "claude.exe" if sys.platform == "win32" else "claude"
    for root in spec.submodule_search_locations:
        candidate = Path(root) / "_bundled" / cli_name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def claude_sdk_masked_env() -> dict[str, str]:
    """Return ClaudeAgentOptions.env overrides masking parent Anthropic API keys."""
    return dict.fromkeys(CLAUDE_API_KEY_ENV_VARS, "")


def build_claude_agent_options(spec: ClaudeOptionsSpec) -> ClaudeAgentOptions:
    """Construct stripped-down ClaudeAgentOptions wired exclusively to Py's FastMCP bridge.

    Sessions are saved so a later process can resume one instead of replaying Py's history as
    text, which would discard the prompt cache, thinking and the native tool transcript.
    """
    return ClaudeAgentOptions(
        model=spec.model,
        resume=spec.resume,
        resume_session_at=spec.resume_at,
        fork_session=spec.fork,
        cwd=spec.cwd,
        settings=json.dumps({"fastMode": spec.fast_mode}) if spec.fast_mode is not None else None,
        cli_path=spec.cli_path,
        tools=list(spec.native_tools),
        setting_sources=[],
        skills=[],
        plugins=[],
        strict_mcp_config=True,
        verbatim_prompts=True,
        system_prompt=cast("Any", spec.system_prompt),
        permission_mode="bypassPermissions",
        allowed_tools=[f"{spec.mcp_prefix}*", *spec.native_tools],
        mcp_servers=cast("Any", {spec.server_name: spec.mcp_http_config}),
        include_partial_messages=True,
        env=claude_sdk_masked_env(),
        effort=cast("Any", spec.effort),
        thinking=cast("Any", spec.thinking),
    )


def build_claude_discovery_options(cli_path: Path) -> ClaudeAgentOptions:
    """Construct lightweight ClaudeAgentOptions for querying live model server info."""
    return ClaudeAgentOptions(
        cli_path=cli_path,
        tools=[],
        setting_sources=[],
        skills=[],
        plugins=[],
        strict_mcp_config=True,
        extra_args={"no-session-persistence": None},
        env=claude_sdk_masked_env(),
    )
