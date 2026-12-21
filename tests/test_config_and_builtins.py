"""Tests for layered TOML config, MCP capabilities, and built-in Git & Plan plugins."""

import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.planning import PlanItem, SqlitePlanStore

from py_agent.bootstrap import main
from py_agent.config import McpServerConfig, PySettings, load_settings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.transcript.widgets import Composer, StatusBar, SystemNoticeCard
from py_agent.plugins import (
    GitPlugin,
    PlanPlugin,
    PluginRegistry,
    register_builtin_plugins,
)


def test_load_settings_merges_global_project_env_and_cli_in_precedence_order(
    monkeypatch,
    tmp_path: Path,
) -> None:
    global_cfg = tmp_path / "global.toml"
    global_cfg.write_text(
        (
            'model = "global:model"\n'
            'reasoning_effort = "high"\n'
            'enabled_plugins = ["git"]\n\n'
            "[mcp_servers.global_docs]\n"
            'url = "https://global.example/mcp"\n'
        ),
        encoding="utf-8",
    )
    workspace = tmp_path / "repo"
    (workspace / ".py").mkdir(parents=True)
    (workspace / ".py" / "config.toml").write_text(
        (
            'model = "project:model"\n'
            'enabled_plugins = ["git", "plan"]\n\n'
            "[mcp_servers.project_docs]\n"
            'url = "https://project.example/mcp"\n'
            'description = "Project docs"\n'
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("PY_REASONING_EFFORT", "medium")
    settings = load_settings(
        project_trusted=True,
        workspace=workspace,
        global_config=global_cfg,
        cli_overrides={"telemetry_enabled": True},
    )
    assert settings.model == "project:model"
    assert settings.reasoning_effort == "medium"
    assert settings.telemetry_enabled is True
    assert settings.enabled_plugins == ("git", "plan")
    assert set(settings.mcp_servers.keys()) == {"global_docs", "project_docs"}
    assert str(settings.mcp_servers["global_docs"].url) == "https://global.example/mcp"
    assert settings.mcp_servers["project_docs"].description == "Project docs"


@pytest.mark.parametrize(
    "invalid",
    [
        {"command": "test", "url": "https://docs.example/mcp"},
        {"command": "  "},
        {"headers": {"A": "b"}},
        {"url": "file:///tmp/invalid"},
        {"url": "https://docs.example/mcp", "args": ["one"]},
        {"env": {"A": "b"}},
        {"native": True},
    ],
)
def test_invalid_mcp_server_config(invalid) -> None:
    with pytest.raises(ValueError, match="McpServerConfig"):
        McpServerConfig.model_validate(invalid)


def test_mcp_server_overrides_do_not_redirect_credentials(tmp_path: Path) -> None:
    global_cfg = tmp_path / "global.toml"
    global_cfg.write_text(
        '[mcp_servers.docs]\nurl = "https://global.example/mcp"\nheaders = {Auth = "private"}\n'
        '[mcp_servers.notes]\ncommand = "test"\nenv = {TOKEN = "private"}\n'
        '[mcp_servers.other]\ncommand = "echo"\n',
        encoding="utf-8",
    )
    (tmp_path / ".py").mkdir()
    (tmp_path / ".py/config.toml").write_text(
        '[mcp_servers.docs]\nurl = "https://project.example/mcp"\n'
        '[mcp_servers.notes]\ncommand = "other"\n'
        '[mcp_servers.other]\nallowed_tools = ["help"]\n',
        encoding="utf-8",
    )
    servers = load_settings(
        project_trusted=True, workspace=tmp_path, global_config=global_cfg
    ).mcp_servers
    assert not servers["docs"].headers
    assert not servers["notes"].env
    assert servers["other"].command == "echo"
    assert servers["other"].allowed_tools == ["help"]


def test_register_builtin_plugins_and_cli_plugins_flag(capsys, tmp_path: Path) -> None:
    registry = PluginRegistry()
    loaded = register_builtin_plugins(registry, ("git", "plan", "unknown-plugin", "git"))
    assert loaded == ["git", "plan"]
    assert registry.names == ("git", "plan")

    assert main(["--plugins", "-w", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "git" in out
    assert "plan" not in out


def _init_git_repo(repo_dir: Path) -> None:
    git_bin = shutil.which("git")
    assert git_bin is not None
    subprocess.run([git_bin, "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        [git_bin, "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [git_bin, "config", "user.name", "Tester"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    tracked = repo_dir / "README.txt"
    tracked.write_text("v1\n", encoding="utf-8")
    subprocess.run([git_bin, "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run([git_bin, "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    tracked.write_text("v1\nv2\n", encoding="utf-8")


@pytest.mark.tui
async def test_git_and_plan_builtin_plugins_integrate_with_core_and_tui(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)

    settings = PySettings(
        workspace=tmp_path,
        session_db=tmp_path / ".py" / "sessions.db",
        plan_db=tmp_path / ".py" / "plans.db",
    )
    settings.resolved_plan_db.parent.mkdir(parents=True, exist_ok=True)
    store = SqlitePlanStore(str(settings.resolved_plan_db))
    await store.set_items(
        [
            PlanItem(id="1", content="Scaffold core", status="completed"),
            PlanItem(id="2", content="Ship plugins", status="in_progress"),
        ]
    )

    plugins = PluginRegistry([GitPlugin(), PlanPlugin()])
    assert len(plugins.agent_capabilities(settings)) == 1

    async def stream_fn(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str]:
        yield "ok"

    runtime = LocalRuntime(
        settings,
        plugins=plugins,
        model=FunctionModel(stream_function=stream_fn),
    )
    app = PyApp(runtime, settings, plugins=plugins, thread_id="default")

    async with app.run_test(size=(120, 36)) as pilot:
        await app.workers.wait_for_complete()
        status_text = str(app.query_one("#status-bar", StatusBar).render())
        assert "(main)" in status_text
        assert "plan:1/2" in status_text

        composer = app.query_one("#composer", Composer)
        composer.load_text("/status")
        await pilot.press("enter")
        await pilot.pause()

        composer.load_text("/diff")
        await pilot.press("enter")
        await pilot.pause()

        composer.load_text("/plan")
        await pilot.press("enter")
        await pilot.pause()

        notices = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert any("README.txt" in text for text in notices)
        assert any("Ship plugins" in text for text in notices)

        composer.load_text("/plan clear")
        await pilot.press("enter")
        await pilot.pause()
        assert await store.get_items() == []
