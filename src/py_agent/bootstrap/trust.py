"""Local startup and operator commands for project trust."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

lazy from py_agent.config import load_settings
lazy from py_agent.config.trust import TrustChoice, apply_trust_choice, trust_decisions
lazy from py_agent.interfaces.tui.boot.trust import prompt_for_trust


def add_trust_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--trust",
        dest="project_trusted",
        action="store_true",
        default=None,
        help="Load local project settings and resources for this invocation.",
    )
    group.add_argument(
        "--no-trust",
        dest="project_trusted",
        action="store_false",
        help="Skip local project settings and resources for this invocation.",
    )


def interactive_startup(args: argparse.Namespace) -> bool:
    """Avoid asking for trust during a service, inspection command or piped run."""
    noninteractive = (
        args.prompt is not None,
        args.serve,
        args.acp,
        args.json_events,
        args.agents,
        args.plugins,
        args.skills,
        args.sessions,
        args.providers,
    )
    return not any(noninteractive) and sys.stdin.isatty() and sys.stdout.isatty()


def ask_local_trust(workspace: Path, resources: tuple[str, ...]) -> TrustChoice | None:
    return prompt_for_trust(workspace, resources)


def run_trust_subcommand(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="py trust",
        description="Trust a local folder and its descendants for future Py processes.",
    )
    parser.add_argument("-w", "--workspace", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="List saved folder decisions.")
    group.add_argument("--revoke", action="store_true", help="Save a denial for this folder.")
    group.add_argument("--forget", action="store_true", help="Restore inheritance for this folder.")
    args = parser.parse_args(argv)
    if args.list:
        decisions = trust_decisions()
        if not decisions:
            print("No saved project trust decisions.")
        for folder, trusted in sorted(decisions.items()):
            print("trusted" if trusted else "untrusted", folder, sep="\t")
        return 0
    workspace = load_settings(workspace=args.workspace, project_trusted=False).resolved_workspace
    choice, action = TrustChoice.TRUST, "Trusted"
    if args.revoke:
        choice, action = TrustChoice.DENY, "Marked untrusted"
    elif args.forget:
        choice, action = TrustChoice.FORGET, "Removed the saved decision for"
    apply_trust_choice(workspace, choice)
    print(f"{action} {workspace} for future Py processes.")
    return 0
