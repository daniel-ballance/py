"""Exercise a real plugin wheel, in a separate Py environment and through Harness."""

import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from ag_ui.core import EventType
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.bootstrap import build_parser, build_settings_from_args, main
from py_agent.bootstrap.plugins import load_all_plugins
from py_agent.config import PySettings, load_settings, resolve_py_home, update_enabled_plugins
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp
from py_agent.plugins import PluginRegistry
from py_agent.plugins.registry import panel_specs
from py_agent.protocol import RunRequest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "py-project-info"


def _uv(*args: str | Path, **env: str) -> None:
    uv = shutil.which("uv")
    assert uv is not None
    subprocess.run(
        [uv, "--offline", *args],
        check=True,
        cwd=ROOT,
        env={**os.environ, **env},
    )


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    output = tmp_path_factory.mktemp("dist")
    _uv("build", "--out-dir", output, EXAMPLE)
    (built,) = output.glob("py_project_info-*.whl")
    return built


@pytest.mark.integration
def test_install_manage_and_remove_in_an_isolated_py_environment(tmp_path, wheel):
    env = tmp_path / "environment"
    _uv("sync", "--locked", "--no-dev", UV_PROJECT_ENVIRONMENT=str(env))
    workspace = tmp_path / "project"
    workspace.mkdir()

    def py(*args: str | Path, status: int = 0) -> str:
        result = subprocess.run(
            [env / "bin/py", *args],
            cwd=workspace,
            env={
                **os.environ,
                "UV_OFFLINE": "1",
                "UV_NO_INDEX": "1",
                "UV_FIND_LINKS": str(wheel.parent),
                "UV_TARGET": str(tmp_path / "wrong-target"),
            },
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == status, result.stderr
        return result.stdout if not status else result.stderr

    py("install", "py-project-info")
    py("update", "py-project-info")
    assert not (tmp_path / "wrong-target").exists()
    assert "py-project-info\t0.1.0\tproject_info" in py("list")
    assert "project_info\tenabled\t(entrypoint)" in py("plugins", "list")
    assert "No installed plugin" in py("remove", "py", status=1)
    py("update", "py-project-info", "--from", wheel)
    assert "--from" in py("update", "py-project-info", status=1)
    py("update", "py-project-info", "--from", EXAMPLE)
    py("plugins", "disable", "project_info", "--global")
    assert "py-project-info" in py("list")
    assert "project_info\tdisabled\t(entrypoint)" in py("plugins", "list")
    py("plugins", "enable", "project_info", "--global")
    assert "project_info\tenabled\t(entrypoint)" in py("plugins", "list")
    py("remove", "py-project-info")
    assert "No plugin packages" in py("list")
    assert "project_info" not in py("plugins", "list")
    assert "project-brief" not in py("--skills").splitlines()
    assert "packaging-reviewer" not in py("--agents")


def test_package_listing_does_not_import_entry_points(tmp_path, monkeypatch, capsys):
    info = tmp_path / "failing-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: failing\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text("[py.plugins]\nbad = py_broken:Bad\n")
    (tmp_path / "py_broken.py").write_text("raise AssertionError('imported')")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(["list"]) == 0
    assert "failing\t1.0\tbad" in capsys.readouterr().out
    assert main(["plugins", "list"]) == 1
    assert "bad\tfailed" in capsys.readouterr().out


@pytest.fixture
def workspace(tmp_path, wheel, monkeypatch):
    target = tmp_path / "site"
    _uv("pip", "install", "--no-deps", "--target", target, wheel)
    monkeypatch.syspath_prepend(str(target))
    project = tmp_path / "demo"
    project.mkdir()
    try:
        yield project
    finally:
        sys.modules.pop("py_project_info", None)


def test_package_choices_preserve_inherited_disables_and_explicit_requirements(workspace):
    home = resolve_py_home()
    home.mkdir()
    (home / "config.toml").write_text('disabled_plugins = ["web", "project_info"]')
    flags = ["-w", str(workspace)]
    assert main(["trust", *flags]) == 0
    assert main(["plugins", "enable", "project_info", *flags]) == 0
    config = workspace / ".py/config.toml"
    assert tomllib.loads(config.read_text()) == {"disabled_plugins": ["web"]}
    config.write_text('enabled_plugins = ["skills", "project_info"]')
    assert main(["plugins", "disable", "project_info", *flags]) == 0
    assert main(["plugins", "enable", "project_info", *flags]) == 0
    settings = load_settings(workspace=workspace)
    assert settings.disabled_plugins == ("web",)
    assert settings.enabled_plugins == ("skills", "project_info")


def test_first_plugin_restarts_discovery_after_explicit_opt_out(workspace):
    config = workspace / ".py/config.toml"
    assert (
        update_enabled_plugins(
            config, action="disable", plugin_name="git", current_enabled=("git",)
        )
        == ()
    )
    assert main(["plugins", "enable", "project_info", "-w", str(workspace)]) == 0
    settings = load_settings(workspace=workspace, project_trusted=True)
    assert settings.enabled_plugins == ("project_info",)
    assert settings.disabled_plugins == ("git",)
    registry = PluginRegistry()
    load_all_plugins(registry, settings)
    assert "project_info" in registry.names


def test_packaged_agent_uses_read_only_profile(workspace):
    args = build_parser().parse_args(["-w", str(workspace), "--agent", "packaging-reviewer"])
    settings = build_settings_from_args(args, plugins=PluginRegistry())
    assert settings.active_agent == "packaging-reviewer"
    assert not settings.shell_tools
    assert settings.filesystem_tools == ("read_file", "list_files", "grep")


def test_disabling_package_hides_all_contributions(workspace, capsys):
    flags = ["-w", str(workspace)]
    assert main(["--skills", *flags]) == 0
    assert "project-brief" in capsys.readouterr().out.splitlines()
    assert main(["--agents", *flags]) == 0
    assert "packaging-reviewer" in capsys.readouterr().out
    assert main(["plugins", "disable", "project_info", "--global", *flags]) == 0
    registry = PluginRegistry()
    settings = build_settings_from_args(build_parser().parse_args(flags), plugins=registry)
    assert "project_info" not in registry.names
    assert not registry.skill_dirs
    assert not registry.agent_dirs
    assert "project_info" not in panel_specs(registry)
    assert all(c.id != "project_info" for c in registry.agent_capabilities(settings))


@pytest.mark.integration
@pytest.mark.tui
@pytest.mark.parametrize("show_extras", [True, False])
async def test_package_shares_config_across_tui_and_deferred_code_mode(workspace, show_extras):
    (workspace / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndynamic = ["version"]\nrequires-python = ">=3.12"\n'
        '[project.optional-dependencies]\ndocs = ["mkdocs"]'
    )
    config = workspace / ".py/config.toml"
    config.parent.mkdir()
    config.write_text(f"[plugins.project_info]\nshow_extras = {str(show_extras).lower()}")
    settings = load_settings(workspace=workspace, project_trusted=True)
    registry = PluginRegistry()
    load_all_plugins(registry, settings)
    results = []

    async def script(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        assert "project_info" not in [tool.name for tool in info.function_tools]
        if len(messages) == 1:
            yield {0: DeltaToolCall(name="load_capability", json_args='{"id":"project_info"}')}
        elif len(messages) == 3:
            yield {0: DeltaToolCall(name="run_code", json_args='{"code":"await project_info()"}')}
        else:
            part = messages[-1].parts[0]
            assert isinstance(part, ToolReturnPart)
            results.append(part.content)
            yield "done"

    model = FunctionModel(stream_function=script)
    async with LocalRuntime(settings, plugins=registry, model=model) as runtime:
        assert "project_info" in runtime.session_info("demo").deferred_capabilities
        assert "project-brief" in runtime.list_skills()
        assert "project_info" in await runtime.render_skill_prompt("project-brief")
        transport = httpx2.ASGITransport(app=create_http_app(runtime))
        remote = RemoteHttpRuntime("http://test", transport=transport)
        client = PySettings(workspace=workspace.parent, no_plugins=True)
        app = PyApp(remote, client, thread_id="demo")
        async with app.run_test():
            assert "project_info" not in app._extensions.panels._views
            action = await app._commands.dispatch(
                "/project-info", runtime=remote, current_model="test", current_thread_id="demo"
            )
        assert action.notice is not None
        assert "demo · version dynamic" in action.notice
        assert ">=3.12" in action.notice
        assert ("docs" in action.notice) == show_extras
        request = RunRequest(thread_id="demo", prompt="Inspect this package")
        events = [event async for event in runtime.run_stream(request)]
        assert events[-1].type == EventType.RUN_FINISHED, events[-1]
        assert results == [action.notice]
        assert "project_info" in runtime.session_info("demo").nested_tool_names
