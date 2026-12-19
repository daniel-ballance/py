"""Plugin inspection and config editing for the py plugins subcommand."""

import argparse
from collections.abc import Sequence
from importlib.metadata import entry_points
from pathlib import Path

from py_agent.bootstrap.plugins import load_all_plugins
from py_agent.bootstrap.trust import add_trust_options
from py_agent.config import PySettings, load_settings, resolve_config_target, update_enabled_plugins
from py_agent.plugins import BUILTIN_PLUGIN_FACTORIES, PLUGIN_ENTRY_POINT_GROUP, PluginRegistry
from py_agent.protocol import PluginInfo


def _list_plugins(settings: PySettings) -> int:
    registry = PluginRegistry()
    load_all_plugins(registry, settings, inspect_only=True)
    rows = registry.inventory.rows
    known = set(BUILTIN_PLUGIN_FACTORIES) | set(settings.disabled_plugins)
    for name in known - {row.name for row in rows}:
        source = "builtin" if name in BUILTIN_PLUGIN_FACTORIES else "external"
        rows.append(PluginInfo(name=name, source=source, state="disabled"))
    if any(row.state == "skipped" for row in rows):
        print("Showing effective plugins. Untrusted project settings and drop-ins are skipped.")
    for row in sorted(rows, key=lambda r: (r.name, r.state != "enabled")):
        columns = [row.name, row.state, f"({row.source})"]
        columns.extend(value for value in (row.origin, row.description, row.detail) if value)
        print("\t".join(" ".join(value.split()) for value in columns))
    return int(any(row.state == "failed" for row in rows))


def _build_plugins_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="py plugins",
        description="Inspect or manage enabled Py plugins in project or global config.toml.",
    )
    sub = parser.add_subparsers(dest="plugin_action")

    list_cmd = sub.add_parser("list", help="List enabled and available built-in plugins.")
    list_cmd.add_argument("-w", "--workspace", type=Path, default=None)
    add_trust_options(list_cmd)

    for action_name, help_text in (
        ("enable", "Enable a plugin in project or global config.toml."),
        ("disable", "Disable a plugin in project or global config.toml."),
    ):
        cmd = sub.add_parser(action_name, help=help_text)
        cmd.add_argument("name", help="Plugin name (for example: git, plan).")
        cmd.add_argument("-w", "--workspace", type=Path, default=None)
        cmd.add_argument(
            "--global",
            dest="global_scope",
            action="store_true",
            help="Write to ~/.py/config.toml instead of .py/config.toml.",
        )
    return parser


def run_plugins_subcommand(sub_argv: Sequence[str]) -> int:
    """Handle `py plugins [list|enable <name>|disable <name>]` cleanly."""
    args = _build_plugins_parser().parse_args(list(sub_argv))
    action = args.plugin_action or "list"
    workspace = getattr(args, "workspace", None)
    if action == "list":
        settings = load_settings(
            workspace=workspace, project_trusted=getattr(args, "project_trusted", None)
        )
        return _list_plugins(settings)

    settings = load_settings(
        workspace=workspace, project_trusted=False if args.global_scope else None
    )
    target = resolve_config_target(
        settings.resolved_workspace,
        global_scope=bool(args.global_scope),
    )
    name = args.name.strip()
    if (
        action == "disable"
        and name == "permissions"
        and settings.global_permissions is not None
        and not args.global_scope
    ):
        print("Global permissions apply here. Use py plugins disable permissions --global.")
        return 1
    installed = name not in BUILTIN_PLUGIN_FACTORIES and bool(
        entry_points(group=PLUGIN_ENTRY_POINT_GROUP, name=name)
    )
    update_enabled_plugins(
        target,
        action="enable" if action == "enable" else "disable",
        plugin_name=name,
        current_enabled=None
        if installed and settings.enabled_plugins
        else settings.enabled_plugins,
        current_disabled=settings.disabled_plugins,
    )
    if not args.global_scope and not settings.project_trusted:
        print(f"Saved the request to {action} '{args.name}' in {target}.")
        print(
            "Project settings are skipped until you trust this folder. "
            "Review it before running py trust."
        )
    else:
        verb = "Enabled" if action == "enable" else "Disabled"
        print(f"{verb} plugin '{name}' in {target}.")
    return 0
