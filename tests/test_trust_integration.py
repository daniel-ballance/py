"""Project trust exercised through Textual, Harness and the bootstrap boundary."""

from collections.abc import AsyncIterator

import pytest
from pydantic_ai import Agent, ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from textual.widgets import OptionList

from py_agent.bootstrap import build_parser, build_settings_from_args
from py_agent.bootstrap.commands import run_interactive_tui
from py_agent.config import load_settings, resolve_py_home
from py_agent.config.trust import TrustChoice, saved_trust
from py_agent.core.agent import build_agent, resolve_agent_spec
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.boot.trust import TrustApp, TrustModal
from py_agent.interfaces.tui.session.ops import encode_restart_handoff
from py_agent.plugins import PluginRegistry
from py_agent.plugins.builtin.subagents import _build_subagent_capabilities
from tests.pilot_helpers import wait_for_screen


@pytest.mark.tui
@pytest.mark.parametrize(
    ("keys", "choice"),
    [
        (["enter"], TrustChoice.SKIP),
        (["home", "enter"], TrustChoice.TRUST),
        (["home", "down", "enter"], TrustChoice.PARENT),
        (["up", "up", "enter"], TrustChoice.SESSION),
        (["up", "enter"], TrustChoice.DENY),
        (["escape"], None),
    ],
)
async def test_startup_modal_defaults_to_skip(tmp_path, keys, choice) -> None:
    app = TrustApp(tmp_path, (".py/config.toml",))
    async with app.run_test(size=(68, 18)) as pilot:
        assert isinstance(app.screen, TrustModal)
        assert app.screen.query_one(OptionList).option_count == 5
        await pilot.press(*keys)
    assert app.return_value is choice


@pytest.mark.tui
async def test_slash_trust_changes_future_launches_only(tmp_path) -> None:
    args = build_parser().parse_args(["-w", str(tmp_path)])
    plugins = PluginRegistry()
    settings = build_settings_from_args(args, plugins=plugins)
    runtime = LocalRuntime(settings, plugins=plugins, model="test")
    app = PyApp(runtime, settings, plugins=plugins)
    async with app.run_test(size=(100, 32)) as pilot:
        assert "/trust" in app._commands.help_text()
        path = tmp_path / ".py/config.toml"
        path.parent.mkdir(exist_ok=True)
        path.write_text('model = "local:test"')
        await app._handle_slash_command("/trust")
        await wait_for_screen(app, pilot, TrustModal)
        await pilot.pause()
        await pilot.press("home", "enter")
        await pilot.pause()
        assert saved_trust(tmp_path) == (tmp_path, True)
        await app._handle_slash_command("/reload")
        assert runtime.session_info("").model == settings.model
        assert load_settings(workspace=tmp_path).model == "local:test"


@pytest.mark.parametrize("trusted", [False, True])
async def test_harness_authority_and_skills_for_parent_and_specialist(tmp_path, trusted) -> None:
    workspace = tmp_path / "project"
    home = resolve_py_home()
    for root, name in [(workspace / ".agents", "project"), (home, "global")]:
        skill = root / "skills" / f"{name}-skill"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}-skill\ndescription: {name} skill description\n---\nDetails"
        )
    (workspace / "AGENTS.md").write_text("Project guidance marker")
    (home / "AGENTS.md").write_text("User guidance marker")
    (home / "agents").mkdir()
    (home / "agents/critic.yaml").write_text("name: critic\ninstructions: Be precise.")
    seen: list[AgentInfo] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(info)
        yield "done"

    model = FunctionModel(stream_function=respond)
    settings = load_settings(workspace=workspace, project_trusted=trusted)
    await build_agent(settings, model=model).run("Hello")
    specialist = resolve_agent_spec(settings, "critic")
    await Agent(model, capabilities=_build_subagent_capabilities(settings, specialist)).run("Hello")
    assert len(seen) == 2
    for request in seen:
        instructions = request.instructions or ""
        assert "User guidance marker" in instructions
        assert ("Project guidance marker" in instructions) is trusted
    parent = seen[0]
    assert "run_code" in {tool.name for tool in parent.function_tools}
    deferred = {cap.id for cap in parent.model_request_parameters.deferred_capabilities}
    assert {"global-skill", "py"} <= deferred
    assert ("project-skill" in deferred) is trusted
    info = LocalRuntime(settings, model=model).session_info("")
    assert {"read_file", "write_file", "shell"} <= set(info.nested_tool_names)


@pytest.mark.parametrize("choice", [TrustChoice.SKIP, TrustChoice.SESSION])
def test_tui_startup_and_restart_keep_temporary_consent(tmp_path, monkeypatch, choice) -> None:
    (tmp_path / ".py").mkdir()
    (tmp_path / ".py/config.toml").write_text('theme = "local"')
    monkeypatch.setattr("py_agent.bootstrap.cli.interactive_startup", lambda _: True)
    monkeypatch.setattr("py_agent.bootstrap.cli.ask_local_trust", lambda *_: choice)
    args = build_parser().parse_args(["-w", str(tmp_path)])
    plugins = PluginRegistry()
    settings = build_settings_from_args(args, plugins=plugins)
    trusted = choice is TrustChoice.SESSION
    assert (settings.theme == "local") is trusted
    assert saved_trust(tmp_path) is None
    captured = []
    monkeypatch.setattr(PyApp, "run", lambda _: encode_restart_handoff("thread", "resume"))

    def restart(*args, **kwargs):
        captured.extend(kwargs["flags"])
        return 0

    monkeypatch.setattr("py_agent.bootstrap.commands.exec_restart_handoff", restart)
    runtime = LocalRuntime(settings, plugins=plugins, model="test")
    assert run_interactive_tui(args, runtime, settings, plugins, (None, False)) == 0
    assert build_parser().parse_args(captured).project_trusted is trusted
