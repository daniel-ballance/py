"""Tests for PyPlugin contracts, `~/.py/` -> `.py/` layering, drop-in loading, and `py` skill."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai.capabilities import Capability, LocalWorkspace
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from py_agent.bootstrap.plugins import load_all_plugins
from py_agent.config import PySettings, bundled_skills_dir, load_settings
from py_agent.core.agent import (
    build_capabilities,
    discover_agent_specs,
    discover_skill_names,
    load_skill_catalog,
)
from py_agent.core.session import LocalRuntime
from py_agent.plugins import (
    CoreCapability,
    PluginContext,
    PluginRegistry,
    PyPlugin,
    SlashCommand,
    TuiExtension,
)
from py_agent.plugins.builtin.skills import SkillIndex, SkillsPlugin
from py_agent.protocol import RunRequest


class SamplePlugin(PyPlugin):
    """Minimal plugin contributing one agent capability and one TUI slash command."""

    name = "sample"
    description = "Sample hybrid plugin."

    def agent_capability(self, ctx: PluginContext) -> CoreCapability:
        prefix = str(ctx.config.get("prefix", "Model"))
        return Capability(id="sample-cap", instructions=f"{prefix}: {ctx.settings.model}")

    def tui_extension(self, ctx: PluginContext) -> TuiExtension:
        _ = ctx
        return TuiExtension(
            commands=[
                SlashCommand(
                    name="ping",
                    description="Respond with pong.",
                    handler=lambda _args: "pong",
                )
            ]
        )


def test_plugin_registry_splits_agent_and_interface_extensions(tmp_path: Path) -> None:
    settings = PySettings(workspace=tmp_path, plugins={"sample": {"prefix": "Active"}})
    registry = PluginRegistry([SamplePlugin()])

    assert registry.names == ("sample",)
    caps = registry.agent_capabilities(settings)
    assert len(caps) == 1
    tui_exts = registry.tui_extensions(settings)
    assert len(tui_exts) == 1
    assert tui_exts[0].commands[0].name == "ping"
    assert isinstance(tui_exts[0].commands, tuple)
    assert registry.interface_extensions("slack", settings) == []

    ctx = registry.context_for(SamplePlugin(), settings)
    assert ctx.workspace == tmp_path.resolve()
    assert ctx.config["prefix"] == "Active"


def test_skill_catalog_and_workspace_authority_require_the_same_plugin(tmp_path: Path) -> None:
    class OtherPlugin(PyPlugin):
        name = "skills"

    settings = PySettings(workspace=tmp_path, project_trusted=False)
    for plugin, enabled in ((OtherPlugin(), False), (SkillsPlugin(), True)):
        registry = PluginRegistry([plugin])
        caps = build_capabilities(settings, plugins=registry)
        workspace = next(cap for cap in caps if isinstance(cap, LocalWorkspace))
        assert SkillIndex(settings, registry).enabled is enabled
        assert workspace.path_authority is not None
        assert (str(bundled_skills_dir()) in workspace.path_authority) is enabled


def test_plugin_registry_duplicate_and_empty_name_validation() -> None:
    registry = PluginRegistry([SamplePlugin()])
    with pytest.raises(ValueError, match="Duplicate plugin name: sample"):
        registry.register(SamplePlugin())
    registry.register(SamplePlugin(), replace=True)
    assert registry.names == ("sample",)

    class _Nameless(PyPlugin):
        pass

    with pytest.raises(ValueError, match="non-empty `name`"):
        registry.register(_Nameless())


def test_global_py_home_to_local_py_precedence_for_config_context_skills_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    py_home = tmp_path / "global_py"
    ws = tmp_path / "project"
    monkeypatch.setenv("PY_HOME", str(py_home))

    py_home.mkdir(parents=True)
    (py_home / "config.toml").write_text(
        'model = "global:model"\n'
        'theme = "nord"\n'
        "[plugins.notes]\n"
        'file = ".py/global.md"\n'
        'tag = "from-global"\n',
        encoding="utf-8",
    )
    (py_home / "AGENTS.md").write_text("Global rule: stay crisp.\n", encoding="utf-8")
    (py_home / "skills" / "shared-skill").mkdir(parents=True)
    (py_home / "skills" / "shared-skill" / "SKILL.md").write_text(
        "---\nname: shared-skill\ndescription: global copy\n---\nGlobal body.\n",
        encoding="utf-8",
    )
    (py_home / "agents").mkdir(parents=True)
    (py_home / "agents" / "helper.yaml").write_text(
        "name: helper\ndescription: Global helper\ninstructions: Help globally.\n",
        encoding="utf-8",
    )

    (ws / ".py").mkdir(parents=True)
    (ws / ".py" / "config.toml").write_text(
        'model = "local:model"\n[plugins.notes]\nfile = ".py/local.md"\n',
        encoding="utf-8",
    )
    (ws / ".py" / "skills" / "shared-skill").mkdir(parents=True)
    (ws / ".py" / "skills" / "shared-skill" / "SKILL.md").write_text(
        "---\nname: shared-skill\ndescription: project override\n---\nProject body.\n",
        encoding="utf-8",
    )
    (ws / ".py" / "agents").mkdir(parents=True)
    (ws / ".py" / "agents" / "helper.yaml").write_text(
        "name: helper\ndescription: Project helper\ninstructions: Help locally.\n",
        encoding="utf-8",
    )

    loaded = load_settings(project_trusted=True, workspace=ws)
    assert loaded.model == "local:model"
    assert loaded.theme == "nord"
    assert loaded.plugins["notes"] == {"file": ".py/local.md", "tag": "from-global"}
    assert loaded.resolved_global_context_files == ((py_home / "AGENTS.md").resolve(),)

    skills = discover_skill_names(loaded)
    assert "shared-skill" in skills
    assert "py" in skills

    agents = discover_agent_specs(loaded)
    assert len(agents) == 1
    assert agents[0].description == "Project helper"


@pytest.mark.integration
async def test_dropin_plugins_override_hot_reload_and_bundle_skills_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    py_home = tmp_path / "global_py"
    ws = tmp_path / "workspace"
    monkeypatch.setenv("PY_HOME", str(py_home))

    (py_home / "plugins").mkdir(parents=True)
    (py_home / "plugins" / "greet.py").write_text(
        "from py_agent.plugins import PluginContext, PyPlugin, SlashCommand, TuiExtension\n"
        "class GlobalGreet(PyPlugin):\n"
        '    name = "greet"\n'
        '    description = "global"\n'
        "    def tui_extension(self, ctx: PluginContext) -> TuiExtension:\n"
        '        return TuiExtension(commands=[SlashCommand("greet", "g", lambda _: "global")])\n',
        encoding="utf-8",
    )

    plugin_skill = ws / "bundled_plugin_skills" / "plug-skill"
    plugin_skill.mkdir(parents=True)
    (plugin_skill / "SKILL.md").write_text(
        "---\nname: plug-skill\ndescription: from plugin\n---\nPlugin skill body.\n",
        encoding="utf-8",
    )
    (ws / ".py" / "plugins").mkdir(parents=True)
    local_plugin = ws / ".py" / "plugins" / "greet.py"
    local_plugin.write_text(
        "from pathlib import Path\n"
        "from py_agent.plugins import PluginContext, PyPlugin, SlashCommand, TuiExtension\n"
        "class LocalGreet(PyPlugin):\n"
        '    name = "greet"\n'
        '    description = "v1"\n'
        f"    skill_dirs = (Path({str(ws / 'bundled_plugin_skills')!r}),)\n"
        "    def tui_extension(self, ctx: PluginContext) -> TuiExtension:\n"
        '        cmd = SlashCommand("greet", "v1", lambda _: "local-v1")\n'
        "        return TuiExtension(commands=[cmd])\n",
        encoding="utf-8",
    )

    settings = load_settings(project_trusted=True, workspace=ws)
    registry = PluginRegistry()
    records = load_all_plugins(registry, settings, include_entry_points=False)
    greet_rec = next(rec for rec in records if rec.name == "greet")
    assert greet_rec.source == "project"
    assert greet_rec.description == "v1"

    ext_v1 = [
        e for e in registry.tui_extensions(settings) if any(c.name == "greet" for c in e.commands)
    ]
    assert ext_v1[0].commands[0].handler("") == "local-v1"
    assert "plug-skill" in discover_skill_names(settings, extra_dirs=registry.skill_dirs)

    local_plugin.write_text(
        "from py_agent.plugins import PluginContext, PyPlugin, SlashCommand, TuiExtension\n"
        "class LocalGreet(PyPlugin):\n"
        '    name = "greet"\n'
        '    description = "v2"\n'
        "    def tui_extension(self, ctx: PluginContext) -> TuiExtension:\n"
        '        cmd = SlashCommand("greet", "v2", lambda _: "local-v2")\n'
        "        return TuiExtension(commands=[cmd])\n",
        encoding="utf-8",
    )
    reloaded = registry.reload(settings)
    ext_v2 = [
        e for e in reloaded.tui_extensions(settings) if any(c.name == "greet" for c in e.commands)
    ]
    assert ext_v2[0].commands[0].handler("") == "local-v2"


@pytest.mark.integration
async def test_bundled_py_skill_and_runnable_plugin_asset_examples(tmp_path: Path) -> None:
    skill_root = bundled_skills_dir() / "py"
    assert (skill_root / "SKILL.md").is_file()
    for ref in ("configuration.md", "plugins.md", "agents-and-skills.md", "providers-and-tui.md"):
        assert (skill_root / "references" / ref).is_file()

    ws = tmp_path / "demo"
    (ws / ".py" / "plugins").mkdir(parents=True)
    for asset_name, target_name in (
        ("minimal_tui_plugin.py.example", "hello.py"),
        ("hybrid_plugin.py.example", "notes.py"),
    ):
        src = (skill_root / "assets" / asset_name).read_text(encoding="utf-8")
        (ws / ".py" / "plugins" / target_name).write_text(src, encoding="utf-8")

    (ws / ".py" / "config.toml").write_text(
        '[plugins.hello]\ngreeting = "Howdy"\n[plugins.notes]\nfile = ".py/custom-notes.md"\n',
        encoding="utf-8",
    )
    settings = load_settings(project_trusted=True, workspace=ws)
    catalog = await load_skill_catalog(settings)
    assert any(skill.name == "py" for skill in catalog.skills)

    registry = PluginRegistry()
    load_all_plugins(registry, settings, include_entry_points=False)
    assert "hello" in registry.names
    assert "notes" in registry.names

    hello_ext = next(
        ext
        for ext in registry.tui_extensions(settings)
        if any(c.name == "hello" for c in ext.commands)
    )
    assert hello_ext.commands[0].handler("Py") == "Howdy, Py!"

    async def notes_stream(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | DeltaToolCalls]:
        if len(messages) == 1:
            assert "notes:" in (info.instructions or "")
            yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "notes"}')}
            return
        if len(messages) == 3:
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args='{"code": "await add_note(text=\'ship clean plugins\')"}',
                )
            }
            return
        yield "Noted."

    runtime = LocalRuntime(
        settings,
        plugins=registry,
        model=FunctionModel(stream_function=notes_stream),
    )
    async with runtime:
        tid = await runtime.new_session()
        _ = [ev async for ev in runtime.run_stream(RunRequest(thread_id=tid, prompt="add note"))]

    notes_file = ws / ".py" / "custom-notes.md"
    assert notes_file.is_file()
    assert "ship clean plugins" in notes_file.read_text(encoding="utf-8")
