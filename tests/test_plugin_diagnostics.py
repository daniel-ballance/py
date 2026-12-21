"""Discovery, activation and reload reports share the same effective inventory."""

import importlib.util
from collections.abc import AsyncIterator
from importlib.metadata import EntryPoint
from pathlib import Path

import httpx2
import pytest
from pydantic_ai import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from py_agent.bootstrap import main
from py_agent.bootstrap.plugins import load_all_plugins
from py_agent.config import PySettings, load_settings, resolve_py_home
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.http import RemoteHttpRuntime, create_http_app
from py_agent.interfaces.tui import PyApp, SlashCommandRouter
from py_agent.interfaces.tui.input.slash_menu import BUILTIN_SLASH_SPECS
from py_agent.interfaces.tui.transcript.widgets import SystemNoticeCard
from py_agent.plugins import PluginRegistry
from py_agent.protocol import PluginChanges


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _plugin(name: str, description: str, command: str = "") -> str:
    base = (
        "from py_agent.plugins import PyPlugin, SlashCommand, TuiExtension\n"
        "class Example(PyPlugin):\n"
        f"    name = {name!r}\n"
        f"    description = {description!r}\n"
    )
    if not command:
        return base
    return base + (
        "    def tui_extension(self, ctx):\n"
        f"        cmd = SlashCommand({command!r}, 'Test', lambda _: self.description)\n"
        "        return TuiExtension(commands=[cmd])\n"
    )


async def _reply(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "ok"


def _runtime(ws: Path) -> tuple[LocalRuntime, PluginRegistry, PySettings]:
    settings = load_settings(project_trusted=True, workspace=ws)
    registry = PluginRegistry()
    load_all_plugins(registry, settings, include_entry_points=False)
    runtime = LocalRuntime(settings, plugins=registry, model=FunctionModel(stream_function=_reply))
    return runtime, registry, settings


def test_untrusted_project_lists_skipped_sources_and_trusted_preview(tmp_path, capsys) -> None:
    flags = ["-w", str(tmp_path)]
    assert main(["plugins", "enable", "plan", *flags]) == 0
    assert "skipped" in capsys.readouterr().out
    _write(tmp_path / ".py/plugins/drop.py", _plugin("local", "Local plugin"))
    assert main(["plugins", "list", *flags]) == 0
    out = capsys.readouterr().out
    assert ".py/config.toml\tskipped\t(project)" in out
    assert ".py/plugins\tskipped\t(project)" in out
    assert "drop.py" not in out
    assert "plan\tenabled" not in out
    assert main(["plugins", "list", "--trust", *flags]) == 0
    preview = capsys.readouterr().out
    assert "plan\tenabled\t(builtin)" in preview
    assert "local\tenabled\t(project)\tdrop.py\tLocal plugin" in preview
    assert main(["--plugins", *flags]) == 0
    assert "local" not in capsys.readouterr().out
    assert not (resolve_py_home() / "trust.json").exists()


def test_inspection_skips_malformed_untrusted_toml_and_imports(tmp_path, capsys) -> None:
    _write(tmp_path / ".py/config.toml", "invalid = [")
    _write(tmp_path / ".py/plugins/broken.py", "raise AssertionError()")
    assert main(["plugins", "list", "-w", str(tmp_path)]) == 0
    assert "skipped" in capsys.readouterr().out
    assert main(["plugins", "enable", "plan", "--global", "-w", str(tmp_path)]) == 0
    assert "plan" in load_settings(workspace=tmp_path).active_builtins


def test_listing_collects_source_failures_and_normal_launch_is_strict(tmp_path, capsys) -> None:
    directory = tmp_path / ".py/plugins"
    _write(directory / "good.py", _plugin("healthy", "Usable"))
    _write(directory / "invalid.py", "def wrong:\n")
    _write(directory / "broken.py", "import py_missing_dependency_example")
    _write(directory / "bad_factory.py", "def create_plugin(): return object()")
    _write(directory / "fatal.py", "raise SystemExit('private settings')")
    _write(directory / "failing/__init__.py", "raise RuntimeError('private settings')")
    flags = ["--trust", "-w", str(tmp_path)]
    assert main(["plugins", "list", *flags]) == 1
    out = capsys.readouterr().out
    assert "healthy\tenabled" in out
    assert "invalid\tfailed" in out
    assert "SyntaxError at line 1" in out
    assert "Missing dependency 'py_missing_dependency_example'" in out
    assert "create_plugin() must return a PyPlugin" in out
    assert "failing/__init__.py" in out
    assert "SystemExit" in out
    assert "private settings" not in out
    assert main(["--plugins", *flags]) == 1
    error = capsys.readouterr().err
    assert "Plugin discovery failed" in error
    assert "broken.py" in error
    assert "Traceback" not in error
    assert "private settings" not in error
    assert main(["--no-plugins", "--plugins", *flags]) == 0
    assert not capsys.readouterr().out


def test_overrides_disabled_sources_and_missing_names(tmp_path, capsys, monkeypatch) -> None:
    _write(
        tmp_path / ".py/config.toml",
        'enabled_plugins = ["plan", "typo"]\ndisabled_plugins = ["blocked", "off"]',
    )
    _write(resolve_py_home() / "plugins/a.py", _plugin("plan", "User plan"))
    _write(tmp_path / ".py/plugins/b.py", _plugin("plan", "Project plan"))
    _write(tmp_path / ".py/plugins/off.py", "raise AssertionError()")
    entries = [
        EntryPoint(name="blocked", group="py.plugins", value="missing:factory"),
        EntryPoint(name="installed", group="py.plugins", value="py_agent.plugins:PlanPlugin"),
    ]
    monkeypatch.setattr("py_agent.bootstrap.plugins.entry_points", lambda **_: entries)
    assert main(["plugins", "list", "-w", str(tmp_path), "--trust"]) == 0
    out = capsys.readouterr().out
    assert "plan\tenabled\t(project)\tb.py\tProject plan" in out
    assert "plan\toverridden\t(global)\ta.py" in out
    assert "plan\toverridden\t(entrypoint)\tinstalled" in out
    assert "plan\toverridden\t(builtin)" in out
    assert "Replaced by project · b.py" in out
    assert "off\tdisabled\t(project)" in out
    assert "blocked\tdisabled\t(entrypoint)" in out
    assert "typo\tmissing\t(external)" in out


def test_entry_point_failure_isolated_and_optional_extras_are_lazy(tmp_path, monkeypatch) -> None:
    entry = EntryPoint(name="missing", group="py.plugins", value="py_absent_example:factory")
    monkeypatch.setattr("py_agent.bootstrap.plugins.entry_points", lambda **_: [entry])
    _write(
        tmp_path / ".py/config.toml",
        'enabled_plugins = ["mcp", "web"]\n[mcp_servers.docs]\ncommand = "never-run"',
    )
    settings = load_settings(workspace=tmp_path, project_trusted=True)
    registry = PluginRegistry()
    original = importlib.util.find_spec

    def lookup(name):
        return None if name in {"fastmcp", "ddgs", "duckduckgo_search"} else original(name)

    monkeypatch.setattr(importlib.util, "find_spec", lookup)
    load_all_plugins(registry, settings, inspect_only=True)
    inventory = registry.inventory
    assert "uv run --extra mcp py" in inventory.active["mcp"].detail
    assert "Local fallback" in inventory.active["web"].detail
    assert "py_absent_example" in inventory.diagnostics[0].detail
    assert inventory.diagnostics[0].state == "failed"
    settings.plugins = {"web": {"local": False}}
    clean = PluginRegistry()
    load_all_plugins(clean, settings, include_entry_points=False)
    assert not clean.inventory.active["web"].detail


@pytest.mark.tui
async def test_slash_plugins_and_transactional_reload(tmp_path) -> None:
    path = tmp_path / ".py/plugins/version.py"
    _write(path, _plugin("version", "First", "who"))
    runtime, registry, settings = _runtime(tmp_path)
    app = PyApp(runtime, settings, plugins=registry)
    async with app.run_test() as pilot:
        assert "/plugins" in app._commands.help_text()
        assert "/plugins" in {entry.command for entry in BUILTIN_SLASH_SPECS}
        await app._handle_slash_command("/plugins")
        await pilot.pause()
        assert any(
            "version  (project · version.py)  First" in str(card.render())
            for card in app.query(SystemNoticeCard)
        )
        original = registry.inventory
        for bad in ("def oops:", _plugin("version", "Conflict", "plugins")):
            _write(path, bad)
            assert await app._modals.perform_reload() is None
            assert registry.inventory is original
            action = await app._commands.dispatch("/who", runtime=runtime, current_model="test")
            assert action.notice == "First"
        _write(path, _plugin("version", "First", "newwho"))
        _write(path.parent / "added.py", _plugin("newcomer", "Added"))
        _write(tmp_path / ".py/config.toml", 'disabled_plugins = ["git"]')
        result = await app._modals.perform_reload()
        assert result is not None
        assert result.plugin_changes == PluginChanges(
            added=["newcomer"], removed=["git"], changed=["version"]
        )
        await pilot.pause()
        notices = "\n".join(str(card.render()) for card in app.query(SystemNoticeCard))
        assert "SyntaxError" in notices
        assert "reserved slash command: /plugins" in notices
        assert "added newcomer" in notices
        assert "removed git" in notices
        assert "changed version" in notices
        second = await app._modals.perform_reload()
        assert second is not None
        assert second.plugin_changes == PluginChanges()


@pytest.mark.integration
async def test_http_inventory_changes_and_failed_reload(tmp_path) -> None:
    folder = tmp_path / ".py/plugins"
    source = folder / "sample.py"
    _write(source, _plugin("sample", "Server extension"))
    _write(tmp_path / ".py/config.toml", '[plugins.sample]\nkey = "private-contents"')
    runtime, _, _ = _runtime(tmp_path)
    transport = httpx2.ASGITransport(app=create_http_app(runtime))
    remote = RemoteHttpRuntime("http://testserver", transport=transport)
    async with runtime, remote:
        router = SlashCommandRouter()
        client = PluginRegistry()
        load_all_plugins(client, PySettings(enabled_plugins=("plan",)), include_entry_points=False)
        router.client_inventory = client.inventory
        action = await router.dispatch("/plugins", runtime=remote, current_model="test")
        text = action.notice or ""
        server, local = text.split("Local client plugins")
        assert "Server plugins" in server
        assert "Server extension" in server
        assert "Server extension" not in local
        assert "plan" in local
        assert "private-contents" not in text
        assert str(tmp_path) not in text
        _write(source, "import py_missing_dependency_example")
        with pytest.raises(ValueError, match="py_missing_dependency_example"):
            await remote.catalog.reload()
        assert "sample" in [row.name for row in runtime.session_info("").plugin_inventory]
        source.unlink()
        result = await remote.catalog.reload()
        assert result.plugin_changes.removed == ["sample"]
        assert "sample" not in [row.name for row in remote.session_info("").plugin_inventory]


@pytest.mark.integration
async def test_connected_reload_separates_client_and_server_failures(tmp_path) -> None:
    server = tmp_path / "server"
    client = tmp_path / "client"
    runtime, _, _ = _runtime(server)
    settings = load_settings(workspace=client, project_trusted=True)
    plugins = PluginRegistry()
    load_all_plugins(plugins, settings, include_entry_points=False)

    def reload_client() -> None:
        replacement = plugins.reload(settings)
        if plugins.validate_reload is not None:
            plugins.validate_reload(replacement, settings)
        plugins.adopt(replacement, settings)

    remote = RemoteHttpRuntime(
        "http://testserver",
        transport=httpx2.ASGITransport(app=create_http_app(runtime)),
        on_reload=reload_client,
    )
    app = PyApp(remote, settings, plugins=plugins)
    server_plugin = server / ".py/plugins/host.py"
    client_plugin = client / ".py/plugins/ui.py"
    async with runtime, app.run_test() as pilot:
        _write(server_plugin, _plugin("host", "On the host"))
        _write(client_plugin, _plugin("ui", "On the client"))
        assert await app._modals.perform_reload() is not None
        await pilot.pause()
        messages = "\n".join(str(card.render()) for card in app.query(SystemNoticeCard))
        assert "added host" in messages
        assert "Local client plugins · added ui" in messages
        _write(client_plugin, "def invalid:")
        server_plugin.unlink()
        assert await app._modals.perform_reload() is None
        await pilot.pause()
        messages = "\n".join(str(card.render()) for card in app.query(SystemNoticeCard))
        assert "Server reloaded, but local client plugins could not reload" in messages
        assert "ui" in plugins.names
        assert "host" not in [row.name for row in remote.session_info("").plugin_inventory]
