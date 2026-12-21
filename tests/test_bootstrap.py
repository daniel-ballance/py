"""Tests for CLI argument parsing and settings assembly."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.bootstrap import build_parser, build_settings_from_args, main
from py_agent.bootstrap.commands import format_resume_hint, resolve_session_target
from py_agent.bootstrap.plugins import load_installed_plugins
from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.plugins import PluginRegistry
from py_agent.protocol import RunRequest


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
    assert "py" in capsys.readouterr().out

    assert main(["--sessions", "-w", str(tmp_path)]) == 0
    assert "No persisted sessions." in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argument", "status", "stream"), [("--help", 0, "out"), ("--no-such-flag", 2, "err")]
)
def test_help_and_usage_errors_exit_through_argparse(
    capsys: pytest.CaptureFixture[str], argument: str, status: int, stream: str
) -> None:
    with pytest.raises(SystemExit) as stop:
        main([argument])
    assert stop.value.code == status
    assert "usage: py" in getattr(capsys.readouterr(), stream)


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


async def test_cli_resume_and_continue_flags_and_hint(capsys, tmp_path: Path) -> None:
    """Verify -r/--resume, -c/--continue, flag conflict errors, and exit resume hint."""
    parser = build_parser()
    assert parser.parse_args(["-r", "py-abc123"]).resume_thread_id == "py-abc123"
    assert parser.parse_args(["--resume", "py-abc123"]).resume_thread_id == "py-abc123"
    assert parser.parse_args(["-r"]).resume_thread_id == ""
    assert parser.parse_args(["--resume"]).resume_thread_id == ""
    assert parser.parse_args(["-c"]).continue_latest is True
    assert parser.parse_args(["--continue"]).continue_latest is True

    assert main(["-c", "-r", "py-abc123"]) == 2
    assert "Cannot combine" in capsys.readouterr().err
    assert main(["-r", "-p", "hello"]) == 2
    assert "--resume without a session ID" in capsys.readouterr().err

    assert format_resume_hint("py-abc123") == "Resume this session with:\n  py --resume py-abc123"
    assert (
        format_resume_hint("py-abc123", connect_url="http://127.0.0.1:8765")
        == "Resume this session with:\n  py --connect http://127.0.0.1:8765 --resume py-abc123"
    )

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        _ = (messages, info)
        yield "Persisted."

    settings = PySettings(workspace=tmp_path, session_db=tmp_path / ".py" / "resume.db")
    runtime = LocalRuntime(settings, model=FunctionModel(stream_function=stream_fn))
    async with runtime:
        for tid in ("py-older-1", "py-latest-2"):
            _ = [ev async for ev in runtime.run_stream(RunRequest(thread_id=tid, prompt="hi"))]

    target_continue, picker_continue = await resolve_session_target(
        parser.parse_args(["-c"]), runtime, settings
    )
    assert target_continue == "py-latest-2"
    assert picker_continue is False

    target_resume, picker_resume = await resolve_session_target(
        parser.parse_args(["-r", "py-older-1"]), runtime, settings
    )
    assert target_resume == "py-older-1"
    assert picker_resume is False

    target_bare, picker_bare = await resolve_session_target(
        parser.parse_args(["-r"]), runtime, settings
    )
    assert target_bare is None
    assert picker_bare is True
