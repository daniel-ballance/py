"""SHIM(antigravity-cli): Normalize tool calls and detect local auth state.

Antigravity prefixes MCP tool names, injects a synthetic toolSummary argument and keeps
its local auth state in a CLI-specific directory.

Remove when: review-by: 2027-06-01
"""

from pathlib import Path


def match_bridged_tool_name(
    raw_name: str | None,
    *,
    server_name: str,
    registered: set[str],
) -> str | None:
    """Normalize MCP tool names across ACP/Claude prefixes back to the registered Py tool name."""
    if raw_name is None or len(raw_name) == 0:
        return None
    prefixes = (
        f"mcp__{server_name}__",
        f"mcp_{server_name}_",
        f"{server_name}__",
        f"{server_name}:",
        f"{server_name}/",
    )
    for prefix in prefixes:
        if raw_name.startswith(prefix):
            stripped = raw_name.removeprefix(prefix)
            if stripped in registered:
                return stripped
    return raw_name if raw_name in registered else None


def strip_synthetic_tool_summary(
    args: dict[str, object],
    allowed_properties: set[str] | None,
) -> dict[str, object]:
    """Remove synthetic `toolSummary` injected by Antigravity unless declared by the tool schema."""
    if "toolSummary" in args and (
        allowed_properties is None or "toolSummary" not in allowed_properties
    ):
        return {k: v for k, v in args.items() if k != "toolSummary"}
    return args


def has_antigravity_auth_dir() -> bool:
    """Check whether `~/.gemini/antigravity-cli` contains local Antigravity auth state."""
    app_dir = Path.home() / ".gemini" / "antigravity-cli"
    return app_dir.is_dir() and any(app_dir.iterdir())
