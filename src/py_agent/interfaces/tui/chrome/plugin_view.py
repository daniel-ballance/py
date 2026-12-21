"""Plain-text plugin inventories and changes for local or connected sessions."""

from collections.abc import Sequence

from py_agent.plugins.inventory import PluginInventory
from py_agent.protocol import AgentRuntime, PluginChanges, PluginInfo, ReloadSummary
from py_agent.protocol.runtime import CachedSessionInfo


def _section(title: str, rows: Sequence[PluginInfo]) -> list[str]:
    active = [row for row in rows if row.state == "enabled"]
    lines = [f"{title} · {len(active)} active"]
    for row in active:
        label = f"  {row.name}  ({row.location})"
        lines.append(f"{label}  {row.description}".rstrip())
        if row.detail:
            lines.append(f"    {row.detail}")
    lines.extend(
        f"  {row.state} · {row.name} ({row.location})  {row.detail}".rstrip()
        for row in rows
        if row.state != "enabled"
    )
    return lines


async def inspect_plugins(
    runtime: AgentRuntime, thread: str, client: PluginInventory | None
) -> str:
    """Read the inventory from the same runtime that owns the tools."""
    remote = isinstance(runtime.catalog, CachedSessionInfo)
    if remote:
        await runtime.catalog.refresh_session_info(thread)
    info = runtime.session_info(thread)
    lines = _section("Server plugins" if remote else "Plugins", info.plugin_inventory)
    if client is not None:
        lines.extend(("", *_section("Local client plugins", client.rows)))
    return "\n".join(lines)


def _changes(changes: PluginChanges) -> str:
    sections = [
        f"{label} {', '.join(names)}"
        for label, names in (
            ("added", changes.added),
            ("removed", changes.removed),
            ("changed", changes.changed),
        )
        if names
    ]
    return " · ".join(sections) or "inventory unchanged"


def reload_notice(
    summary: ReloadSummary,
    before: PluginInventory | None,
    after: PluginInventory | None,
    rows: Sequence[PluginInfo],
) -> str:
    scope = "Server plugins" if after is not None else "Plugins"
    counts = "Reloaded: " + " · ".join(
        f"{count} {label}" if count == 1 else f"{count} {label}s"
        for count, label in (
            (summary.skills_count, "skill"),
            (summary.agents_count, "agent"),
            (summary.models_count, "model"),
        )
    )
    lines = [
        counts,
        f"{scope} · {len(summary.plugins)} active · {_changes(summary.plugin_changes)}",
    ]
    if before is not None and after is not None:
        lines.append(f"Local client plugins · {_changes(after.changes_from(before))}")
    for label, entries in ((scope, rows), ("Local client plugins", after.rows if after else [])):
        missing = [row.name for row in entries if row.state == "missing"]
        if missing:
            lines.append(f"{label} missing · {', '.join(missing)}. See /plugins.")
    return "\n".join(lines)
