"""Bootstrap composition root exports."""

lazy from py_agent.bootstrap.cli import build_parser, build_settings_from_args, main

__all__ = [
    "build_parser",
    "build_settings_from_args",
    "main",
]
