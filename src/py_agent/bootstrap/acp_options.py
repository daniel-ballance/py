"""Command-line options that only shape `py acp`, kept apart from the modules ACP loads."""

import argparse

ACP_PROVIDERS = ("chatgpt", "claude", "google-ai", "x")


def add_acp_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--acp", action="store_true", help="Run as an Agent Client Protocol agent over stdio."
    )
    parser.add_argument(
        "--provider",
        choices=ACP_PROVIDERS,
        default=None,
        help="With acp, offer only this subscription provider's models.",
    )
    parser.add_argument(
        "--without-plugin",
        action="append",
        default=[],
        metavar="NAME",
        help="With acp, leave one plugin out of every session. Repeatable.",
    )
