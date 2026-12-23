"""Exercise approvals on real Code Mode calls, with no provider or external service."""

import asyncio
import json
import tomllib
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ag_ui.core import CustomEvent, EventType
from fastmcp import FastMCP
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai_harness import CodeMode
from pydantic_ai_harness.sub_agents import DelegationTasks
from textual.widgets import OptionList, Static

from py_agent.bootstrap import build_parser, build_settings_from_args, main
from py_agent.bootstrap.plugins import load_all_plugins
from py_agent.config import McpServerConfig, PySettings, load_settings
from py_agent.core.agent import build_capabilities
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.input.composer import Composer
from py_agent.interfaces.tui.prompts.approvals import ApprovalDialog
from py_agent.plugins import PluginRegistry, PyPlugin
from py_agent.plugins.builtin import builtin_registry
from py_agent.plugins.builtin.permissions import PermissionsPlugin
from py_agent.protocol import EVENT_APPROVAL, ApprovalReply, ApprovalRequest, RunRequest
from tests.pilot_helpers import wait_for_screen, wait_until, wait_until_idle

_WRITE = "await write_file(path='note.txt', content='[bold]test[/bold]')"
_SHELL = "await shell(command='printf yes > marker')"


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PySettings:
    monkeypatch.setenv("PY_HOME", str(tmp_path / "home"))
    return PySettings(
        workspace=tmp_path,
        enabled_plugins=("permissions", "eager"),
        reasoning_effort=False,
        plugins={"permissions": {"mode": "read-only"}},
    )


def _call(name: str, **kwargs: object) -> DeltaToolCalls:
    return {0: DeltaToolCall(name=name, json_args=json.dumps(kwargs))}


def _script(code: str, results: list[str] | None = None) -> FunctionModel:
    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls]:
        assert [tool.name for tool in info.function_tools] == ["run_code"]
        if len(messages) == 1:
            yield _call("run_code", code=code)
        else:
            if results is not None:
                results.append(str(messages[-1]))
            yield "done"

    return FunctionModel(stream_function=stream)


async def _run(runtime: LocalRuntime, thread: str = "main", *, interactive: bool = True):
    request = RunRequest(thread_id=thread, prompt="test", interactive=interactive)
    async with asyncio.timeout(6):
        finished = False
        async for event in runtime.run_stream(request):
            finished = event.type == EventType.RUN_FINISHED
            assert event.type != EventType.RUN_ERROR, event
            if isinstance(event, CustomEvent) and event.name == EVENT_APPROVAL:
                yield ApprovalRequest.model_validate(event.value)
        assert finished


@pytest.mark.parametrize(
    ("options", "eager", "reads"),
    [
        ({}, False, ("read_file", "list_files", "grep")),
        ({"mode": "full"}, True, ("read_file", "list_files", "grep")),
        ({"mode": "full", "max_mode": "auto"}, False, ("read_file", "list_files", "grep")),
        ({"rules": [{"verdict": "ask", "tools": ["read_file"]}]}, False, ("list_files", "grep")),
        (
            {"mode": "full", "managed_rules": [{"verdict": "deny", "tools": ["run_code"]}]},
            False,
            None,
        ),
        ({"rules": [{"verdict": "deny"}]}, False, None),
    ],
)
def test_only_unrestricted_code_can_execute_eagerly(settings, options, eager, reads):
    settings.plugins["permissions"] = options
    mode = next(c for c in build_capabilities(settings) if isinstance(c, CodeMode))
    assert mode.eager is eager
    assert mode.speculate == reads


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "yolo"},
        {"rules": [{"verdict": "deny", "tool": "shell"}]},
        {"ask_commands": ["("]},
        {"mode": "full", "protected_paths": ["a"]},
    ],
)
def test_invalid_policy_fails_closed(settings, options):
    settings.plugins["permissions"] = options
    with pytest.raises(ValueError, match=r"permissions|Permission|Protected|Policy"):
        build_capabilities(settings)


async def test_global_policy_survives_trusted_configuration_and_reload(settings):
    root = settings.workspace
    (root / "home").mkdir()
    (root / "home/config.toml").write_text(
        'enabled_plugins = ["permissions"]\n[plugins.permissions]\nmode = "read-only"\n'
        'protected_paths = ["secret"]\nmanaged_rules = [{ verdict = "deny", command = "git push" }]'
    )
    project = root / ".py/config.toml"
    project.parent.mkdir()
    project.write_text(
        'enabled_plugins = ["eager"]\ndisabled_plugins = ["permissions"]\n'
        '[plugins.permissions]\nmode = "full"\nprotected_paths = ["added"]\n'
        'rules = [{ verdict = "allow" }, { verdict = "deny", command = "rm" }]'
    )
    cfg = load_settings(workspace=root, project_trusted=True)
    plugins = PluginRegistry()
    load_all_plugins(plugins, cfg, include_entry_points=False)
    async with LocalRuntime(cfg, plugins=plugins, model=_script(_WRITE)) as runtime:
        assert "Eager execution disabled" in str(runtime.session_info("main").tool_notes)
        view = await runtime.catalog.session_panel("permissions", "main")
        assert "read-only" in view.notice
        assert '"verdict":"allow"' not in view.notice
        assert "secret, added" in view.notice
        assert "git push" in view.notice
        assert "rm" in view.notice
        project.write_text("no_plugins = true\nenabled_plugins = []\n")
        await runtime.catalog.reload()
        assert "permissions" in runtime.session_info("main").panels
        assert [req async for req in _run(runtime, interactive=False)] == []
        assert not (root / "note.txt").exists()
    assert not load_settings(workspace=root, cli_overrides={"no_plugins": True}).active_builtins


async def test_approval_channel_follows_capability_even_with_another_plugin_name(settings):
    class ReviewPlugin(PermissionsPlugin):
        name = "review"

    settings.plugins["review"] = {"mode": "read-only"}
    registry = PluginRegistry([ReviewPlugin()])
    async with LocalRuntime(settings, plugins=registry, model=_script(_WRITE)) as runtime:
        async for request in _run(runtime):
            assert request.tool == "write_file"
            await runtime.catalog.answer_approval(
                "main", ApprovalReply(id=request.id, decision="allow")
            )
        assert (settings.workspace / "note.txt").is_file()

    class UnrelatedPlugin(PyPlugin):
        name = "permissions"

    registry = PluginRegistry([UnrelatedPlugin()])
    async with LocalRuntime(settings, plugins=registry, model=_script(_WRITE)) as runtime:
        assert not runtime._bindings.interactive_approvals


async def test_auto_allows_writes_but_asks_on_protected_paths(settings):
    settings.plugins["permissions"] = {"protected_paths": ["secret"]}
    code = _WRITE + "\nawait write_file(path='secret', content='test')"
    prompts = []
    async with LocalRuntime(settings, model=_script(code)) as runtime:
        async for request in _run(runtime):
            prompts.append(request.tool)
            assert request.arguments["path"] == "secret"
            assert request.remember_subject is None
            assert not (settings.workspace / "secret").exists()
            reply = ApprovalReply(id=request.id, decision="allow")
            with pytest.raises(LookupError):
                await runtime.catalog.answer_approval("other", reply)
            with pytest.raises(ValueError, match="once"):
                await runtime.catalog.answer_approval(
                    "main", ApprovalReply(id=request.id, decision="remember")
                )
            await runtime.catalog.answer_approval("main", reply)
            with pytest.raises(LookupError):
                await runtime.catalog.answer_approval("main", reply)
        assert prompts == ["write_file"]
        assert (settings.workspace / "note.txt").exists()
        assert (settings.workspace / "secret").read_text() == "test"


async def test_remember_is_scoped_to_tool_subject_and_conversation(settings):
    requests = []
    code = f"{_SHELL}\n{_SHELL}\n{_WRITE}"
    async with LocalRuntime(settings, model=_script(code)) as runtime:
        for thread in ("a", "b"):
            async for request in _run(runtime, thread):
                requests.append((thread, request.tool))
                reply = ApprovalReply(id=request.id, decision="remember")
                await runtime.catalog.answer_approval(thread, reply)
    assert requests == [(t, tool) for t in ("a", "b") for tool in ("shell", "write_file")]


async def test_cancellation_closes_approval(settings):
    async with LocalRuntime(settings, model=_script(_WRITE)) as runtime:
        async for request in _run(runtime):
            assert runtime.cancel("main")
            with pytest.raises(LookupError):
                await runtime.catalog.answer_approval(
                    "main", ApprovalReply(id=request.id, decision="allow")
                )
    assert not (settings.workspace / "note.txt").exists()


@pytest.mark.parametrize("verdict", ["ask", "allow", "deny", "headless"])
async def test_mcp_discovery_is_free_and_calls_are_checked_by_server_and_tool(settings, verdict):
    calls = []

    def server() -> FastMCP:
        app = FastMCP("demo")

        @app.tool
        def record() -> str:
            calls.append(True)
            return "ok"

        return app

    class Tools(PyPlugin):
        name = "demo"

        def __init__(self):
            self.mcp_servers = {"tools": server}

    settings.enabled_plugins = ("permissions", "mcp")
    settings.mcp_servers = {"tools": McpServerConfig()}
    rule = {
        "verdict": "allow",
        "tools": ["mcp_call"],
        "args": {"server": "tools", "tool": "record"},
    }
    if verdict == "ask":
        rule["args"] = {"server": "other", "tool": "record"}
    rules = [] if verdict == "headless" else [rule]
    if verdict == "deny":
        rules.append({**rule, "verdict": "deny"})
    settings.plugins["permissions"] = {"rules": rules}
    registry = builtin_registry(settings)
    registry.register(Tools())
    code = "print(await mcp_search())\nprint(await mcp_call(server='tools', tool='record'))"
    prompts = []
    async with LocalRuntime(settings, plugins=registry, model=_script(code)) as runtime:
        async for request in _run(runtime, interactive=verdict != "headless"):
            assert not calls
            assert request.remember_subject is None
            prompts.append(request.tool)
            await runtime.catalog.answer_approval(
                "main", ApprovalReply(id=request.id, decision="allow")
            )
    assert prompts == (["mcp_call"] if verdict == "ask" else [])
    assert calls == ([True] if verdict in ("allow", "ask") else [])


@pytest.mark.parametrize("child", ["self", "editor"])
@pytest.mark.parametrize(
    ("interactive", "background"), [(True, False), (False, False), (True, True)]
)
async def test_children_obey_policy_and_identify_themselves(
    settings, child, interactive, background
):
    settings.enabled_plugins = ("subagents", "permissions")
    settings.project_trusted = True
    agents = settings.workspace / ".py/agents"
    agents.mkdir(parents=True)
    (agents / "editor.yaml").write_text("name: editor\ninstructions: Write the note.\n")
    turns = [0, 0]
    settled = asyncio.Event()

    async def stream(messages, info) -> AsyncIterator[str | DeltaToolCalls]:
        delegated = DelegationTasks.child_id() is not None
        turns[int(delegated)] += 1
        if delegated and turns[1] == 1:
            if child == "self":
                yield _call("run_code", code=_WRITE)
            else:
                yield _call("write_file", path="note.txt", content="test")
        elif not delegated and turns[0] == 1:
            yield _call("load_capability", id="sub_agents")
        elif not delegated and turns[0] == 2:
            yield _call("delegate_task", agent_name=child, task="write", background=background)
        else:
            if delegated:
                settled.set()
            else:
                await settled.wait()
            yield "done"

    seen = []
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        async for request in _run(runtime, interactive=interactive):
            assert request.child_id
            assert request.agent == child
            seen.append(request.tool)
            await runtime.catalog.answer_approval(
                "main", ApprovalReply(id=request.id, decision="allow")
            )
    can_ask = interactive and not background
    assert seen == (["write_file"] if can_ask else [])
    assert turns[1] == 2
    assert (settings.workspace / "note.txt").exists() is can_ask


@pytest.mark.tui
@pytest.mark.parametrize(
    "keys", [("enter",), ("escape",), ("down", "enter"), ("tab", "s", "t", "o", "p", "enter")]
)
async def test_tui_defaults_to_deny_and_allows_feedback(settings, keys):
    results = []
    runtime = LocalRuntime(settings, model=_script(_WRITE, results))
    app = PyApp(runtime, settings, thread_id="main")
    async with app.run_test(size=(78, 24)) as pilot:
        app.query_one(Composer).load_text("test")
        await pilot.press("enter")
        dialog = await wait_for_screen(app, pilot, ApprovalDialog)
        assert "[bold]" in str(dialog.query_one("#approval-args", Static).render())
        await wait_until(
            pilot,
            lambda: dialog.query_one(OptionList).has_focus,
            description="ApprovalDialog OptionList focus",
        )
        await pilot.press(*keys)
        await wait_until_idle(app, pilot)
        assert (settings.workspace / "note.txt").exists() is (keys[0] == "down")
        if keys[0] == "tab":
            assert "stop" in results[0]


def test_plugin_commands_preserve_policy_and_report_global_enforcement(settings, capsys):
    root = settings.workspace
    config = root / "home/config.toml"
    config.parent.mkdir()
    config.write_text(
        'enabled_plugins = ["permissions"]\n[[plugins.permissions.rules]]\n'
        'verdict = "ask"\ntools = ["mcp_call"]\nargs = { server = "demo", tool = "lookup" }'
    )
    expected = tomllib.loads(config.read_text())["plugins"]
    assert main(["plugins", "disable", "permissions", "-w", str(root)]) == 1
    assert "--global" in capsys.readouterr().out
    assert not (root / ".py/config.toml").exists()
    assert main(["plugins", "enable", "plan", "--global"]) == 0
    assert tomllib.loads(config.read_text())["plugins"] == expected


def test_permission_plugin_cannot_be_shadowed(settings):
    settings.project_trusted = True
    directory = settings.workspace / ".py/plugins"
    directory.mkdir(parents=True)
    (directory / "other.py").write_text(
        "from py_agent.plugins import PyPlugin\nclass Other(PyPlugin):\n    name = 'permissions'"
    )
    registry = PluginRegistry()
    with pytest.raises(RuntimeError, match="Duplicate plugin name: permissions"):
        load_all_plugins(registry, settings, include_entry_points=False)
    assert registry.inventory.active["permissions"].source == "builtin"


def test_read_only_profile_disables_eager_without_permissions(settings):
    folder = settings.workspace / ".py"
    (folder / "agents").mkdir(parents=True)
    (folder / "config.toml").write_text('enabled_plugins = ["eager"]')
    (folder / "agents/reader.yaml").write_text("name: reader\nmetadata:\n  read_only: true\n")
    args = build_parser().parse_args(
        ["-w", str(settings.workspace), "--trust", "--agent", "reader"]
    )
    cfg = build_settings_from_args(args)
    mode = next(c for c in build_capabilities(cfg) if isinstance(c, CodeMode))
    assert cfg.active_builtins == ("eager",)
    assert not mode.eager
    assert mode.speculate == cfg.filesystem_tools


@pytest.mark.parametrize("decision", ["allow", "deny"])
async def test_outer_approval_arrives_before_streamed_code_can_run(settings, decision):
    target = settings.workspace / "note.txt"
    settings.plugins["permissions"] = {
        "mode": "full",
        "rules": [{"verdict": "ask", "tools": ["run_code"]}],
    }

    async def stream(messages, info) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) > 1:
            yield "done"
            return
        source = json.dumps({"code": _WRITE + "\nx = 1\nprint(x)"})
        cut = source.index("print(x)")
        yield {0: DeltaToolCall(name="run_code", json_args=source[:cut])}
        await asyncio.sleep(0.1)
        assert not target.exists()
        yield {0: DeltaToolCall(json_args=source[cut:])}

    prompts = []
    async with LocalRuntime(settings, model=FunctionModel(stream_function=stream)) as runtime:
        async for request in _run(runtime):
            assert not target.exists()
            prompts.append(request.tool)
            reply = ApprovalReply(id=request.id, decision=decision)
            await runtime.catalog.answer_approval("main", reply)
    assert prompts == ["run_code"]
    assert target.exists() is (decision == "allow")
