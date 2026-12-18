"""Tests for CLI argument parsing and settings assembly."""

from pathlib import Path

from py_agent.bootstrap import build_parser, build_settings_from_args, main
from py_agent.bootstrap.plugins import load_installed_plugins
from py_agent.plugins import PluginRegistry


def test_cli_parser_and_settings_merge(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "-p",
            "hello",
            "--json",
            "-m",
            "openai-codex:gpt-6.3-astra",
            "--reasoning",
            "medium",
            "-w",
            str(tmp_path),
            "--telemetry",
        ]
    )
    settings = build_settings_from_args(args)
    assert args.prompt == "hello"
    assert args.json_events is True
    assert settings.model == "openai-codex:gpt-6.3-astra"
    assert settings.reasoning_effort == "medium"
    assert settings.resolved_workspace == tmp_path.resolve()
    assert settings.telemetry_enabled is True


def test_cli_reasoning_off_disables_thinking() -> None:
    args = build_parser().parse_args(["--reasoning", "off"])
    settings = build_settings_from_args(args)
    assert settings.reasoning_effort is False


def test_cli_main_version_skills_and_sessions(capsys, tmp_path: Path) -> None:
    assert main(["--version"]) == 0
    assert "py 0.1.0" in capsys.readouterr().out

    assert main(["--skills", "-w", str(tmp_path)]) == 0
    assert "No skills discovered." in capsys.readouterr().out

    assert main(["--sessions", "-w", str(tmp_path)]) == 0
    assert "No persisted sessions." in capsys.readouterr().out


def test_load_installed_plugins_returns_list() -> None:
    registry = PluginRegistry()
    loaded = load_installed_plugins(registry)
    assert isinstance(loaded, list)


def test_cli_network_flags_parse_serve_and_connect() -> None:
    parser = build_parser()
    serve_args = parser.parse_args(["--serve", "--host", "127.0.0.1", "--port", "9001"])
    assert serve_args.serve is True
    assert serve_args.host == "127.0.0.1"
    assert serve_args.port == 9001

    connect_args = parser.parse_args(["--connect", "http://127.0.0.1:9001"])
    assert connect_args.connect_url == "http://127.0.0.1:9001"
