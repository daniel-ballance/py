"""Folder decisions must precede project parsing, discovery and execution."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from stat import S_IMODE

import pytest

from py_agent.bootstrap import build_parser, build_settings_from_args, main
from py_agent.config import PySettings, load_settings, resolve_py_home
from py_agent.config.trust import (
    TrustChoice,
    apply_trust_choice,
    project_resources,
    saved_trust,
    trust_decisions,
)
from py_agent.core.agent import discover_agent_specs, discover_skill_names
from py_agent.core.session.reload import rebuild_settings_and_plugins
from py_agent.plugins import PluginRegistry


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_trust_subcommand_inheritance_overrides_and_forget(tmp_path, capsys) -> None:
    parent = tmp_path / "code"
    project = parent / "repo"
    nested = project / "docs"
    nested.mkdir(parents=True)
    link = tmp_path / "alias"
    link.symlink_to(project, target_is_directory=True)
    _write(project / ".py/config.toml", 'model = "local:test"')
    assert main(["trust", "-w", str(parent)]) == 0
    assert load_settings(workspace=link).model == "local:test"
    assert main(["trust", "--revoke", "--workspace", str(link)]) == 0
    assert saved_trust(nested) == (project, False)
    assert not load_settings(workspace=project).project_trusted
    assert load_settings(workspace=project, project_trusted=True).model == "local:test"
    assert saved_trust(link) == (project, False)
    assert main(["trust", "--list"]) == 0
    out = capsys.readouterr().out
    assert f"trusted\t{parent}\n" in out
    assert f"untrusted\t{project}\n" in out
    assert main(["trust", "--forget", "-w", str(project)]) == 0
    assert saved_trust(nested) == (parent, True)
    assert not load_settings(workspace=project, project_trusted=False).project_trusted
    assert not (project / ".py/trust.json").exists()


def test_trust_store_serializes_writers_and_rejects_invalid_decisions(tmp_path) -> None:
    folders = [tmp_path / f"folder-{i}" for i in range(10)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(lambda p: apply_trust_choice(p, TrustChoice.TRUST), folders))
    assert trust_decisions() == dict.fromkeys(map(str, folders), True)
    store = resolve_py_home() / "trust.json"
    if sys.platform != "win32":
        assert S_IMODE(store.stat().st_mode) == 0o600
    for invalid in ("{", json.dumps({str(tmp_path): "false"}), '{"relative": true}'):
        store.write_text(invalid)
        with pytest.raises(ValueError, match=r"trust\.json"):
            load_settings(workspace=tmp_path)
        with pytest.raises(ValueError, match=r"trust\.json"):
            apply_trust_choice(tmp_path, TrustChoice.TRUST)
        assert store.read_text() == invalid
        assert not load_settings(workspace=tmp_path, project_trusted=False).project_trusted


def test_workspace_cannot_grant_itself_trust_or_move_the_root(tmp_path, monkeypatch) -> None:
    workspace = tmp_path / "project"
    monkeypatch.setenv("PY_WORKSPACE", str(workspace))
    monkeypatch.setenv("PY_PROJECT_TRUSTED", "true")
    monkeypatch.setenv("PY_DEFAULT_PROJECT_TRUST", "always")
    _write(workspace / ".py/trust.json", json.dumps({str(workspace): True}))
    _write(
        workspace / ".py/config.toml",
        'default_project_trust = "always"\nproject_trusted = true\n'
        'workspace = "other"\nmodel = "project:test"\n',
    )
    assert not load_settings().project_trusted
    assert not PySettings().project_trusted
    assert load_settings().model != "project:test"
    assert load_settings(project_trusted=True).resolved_workspace == workspace
    assert not trust_decisions()


def test_global_default_and_saved_decisions(tmp_path) -> None:
    config = resolve_py_home() / "config.toml"
    _write(tmp_path / ".py/config.toml", 'model = "local:test"')
    _write(config, 'default_project_trust = "always"')
    assert load_settings(workspace=tmp_path).model == "local:test"
    apply_trust_choice(tmp_path, TrustChoice.DENY)
    assert not load_settings(workspace=tmp_path).project_trusted
    _write(config, 'default_project_trust = "never"')
    apply_trust_choice(tmp_path, TrustChoice.FORGET)
    never = load_settings(workspace=tmp_path, trust_prompt=lambda *_: TrustChoice.TRUST)
    assert not never.project_trusted
    apply_trust_choice(tmp_path, TrustChoice.TRUST)
    assert load_settings(workspace=tmp_path).project_trusted
    _write(config, 'default_project_trust = "sometimes"')
    with pytest.raises(ValueError, match="default_project_trust"):
        load_settings(workspace=tmp_path.parent)


@pytest.mark.parametrize(
    ("choice", "allowed", "saved"),
    [
        (TrustChoice.TRUST, True, True),
        (TrustChoice.PARENT, True, True),
        (TrustChoice.SESSION, True, None),
        (TrustChoice.DENY, False, False),
        (TrustChoice.SKIP, False, None),
        (None, False, None),
    ],
)
def test_prompt_only_on_project_resources(tmp_path, choice, allowed, saved) -> None:
    ws = tmp_path / "repo"
    for name in ("AGENTS.md", "CLAUDE.md", ".py/sessions.db", ".py/plans.db", ".py/.gitignore"):
        _write(ws / name, "")
    prompted = []

    def choose(workspace, resources):
        prompted.append((workspace, resources))
        return choice

    assert not load_settings(workspace=ws, trust_prompt=choose).project_trusted
    assert not prompted
    resources = (".py/config.toml", ".agents/skills", ".py/plugins", ".py/agents", ".py/skills")
    _write(ws / resources[0], 'model = "local:test"')
    for name in resources[1:]:
        (ws / name).mkdir(parents=True)
    settings = load_settings(workspace=ws, trust_prompt=choose)
    assert prompted == [(ws, resources)]
    assert settings.project_trusted is allowed
    assert (settings.model == "local:test") is allowed
    folder = ws.parent if choice is TrustChoice.PARENT else ws
    assert trust_decisions() == ({} if saved is None else {str(folder): saved})
    if saved is None:
        assert not resolve_py_home().exists()


def test_parent_choice_removes_child_override(tmp_path) -> None:
    apply_trust_choice(tmp_path, TrustChoice.DENY)
    apply_trust_choice(tmp_path, TrustChoice.PARENT)
    assert trust_decisions() == {str(tmp_path.parent): True}


@pytest.mark.parametrize(
    "flags",
    [
        ["-p", "hello"],
        ["-p", "hi", "--json"],
        ["--serve"],
        ["--agents"],
        ["--plugins"],
        ["--providers"],
        ["--sessions"],
        ["--skills"],
        ["--connect", "http://local", "--skills"],
    ],
)
def test_noninteractive_commands_never_prompt(tmp_path, monkeypatch, flags) -> None:
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("py_agent.bootstrap.cli.ask_local_trust", pytest.fail)
    _write(tmp_path / ".py/config.toml", "broken = [")
    args = build_parser().parse_args(["-w", str(tmp_path), *flags])
    assert not build_settings_from_args(args).project_trusted


def test_skip_precedes_config_and_module_import(tmp_path, capsys) -> None:
    _write(tmp_path / ".py/config.toml", "invalid = [")
    _write(tmp_path / ".py/plugins/bad.py", "raise AssertionError('ran project code')")
    _write(
        resolve_py_home() / "plugins/example.py",
        "from py_agent.plugins import PyPlugin\n"
        "class Example(PyPlugin):\n    name = 'global-only'\n",
    )
    for command in (["--plugins"], ["plugins", "list"], ["--no-trust", "--plugins"]):
        assert main([*command, "-w", str(tmp_path)]) == 0
        assert "global-only" in capsys.readouterr().out
    assert main(["trust", "-w", str(tmp_path)]) == 0
    assert main(["--no-trust", "--plugins", "-w", str(tmp_path)]) == 0
    assert main(["trust", "--revoke", "-w", str(tmp_path)]) == 0
    assert main(["--trust", "--plugins", "-w", str(tmp_path)]) == 1
    assert "Error" in capsys.readouterr().err


def test_project_config_and_catalogs_do_not_leak_through_alternate_roots(tmp_path) -> None:
    ws = tmp_path / "repo"
    home = resolve_py_home()
    _write(home / "config.toml", '[mcp_servers.docs]\ncommand = "global"')
    _write(ws / ".py/config.toml", '[mcp_servers.docs]\ncommand = "project"')
    _write(home / "agents/reader.yaml", "name: reader\ninstructions: Global only")
    _write(ws / ".py/agents/reader.yaml", "invalid agent")
    for root in (ws / ".py/skills", ws / ".agents/skills"):
        _write(root / "local/SKILL.md", "---\nname: local\ndescription: Local\n---\n")
    alias = tmp_path / "skill-alias"
    alias.symlink_to(ws / ".agents/skills")
    settings = load_settings(workspace=ws)
    assert settings.mcp_servers["docs"].command == "global"
    assert (
        load_settings(workspace=ws, project_trusted=True).mcp_servers["docs"].command == "project"
    )
    assert discover_skill_names(settings, extra_dirs=(alias, ws / ".py/skills")) == ["py"]
    agents = discover_agent_specs(settings, extra_dirs=(ws / ".py/agents",))
    assert [a.name for a in agents] == ["reader"]


@pytest.mark.parametrize("flag", ["--trust", "--no-trust"])
def test_reload_pins_workspace_and_process_decision(tmp_path, monkeypatch, flag) -> None:
    ws = tmp_path / "repo"
    monkeypatch.setenv("PY_WORKSPACE", str(ws))
    args = build_parser().parse_args([flag, "--connect", "http://local"])
    registry = PluginRegistry()
    settings = build_settings_from_args(args, plugins=registry)
    trusted = flag == "--trust"
    assert settings.project_trusted is trusted
    assert not project_resources(ws)
    _write(ws / ".py/config.toml", 'model = "local:test"')
    monkeypatch.setenv("PY_WORKSPACE", str(tmp_path))
    apply_trust_choice(ws, TrustChoice.DENY if trusted else TrustChoice.TRUST)
    client = build_settings_from_args(args, current=settings)
    host, _ = rebuild_settings_and_plugins(settings, registry)
    for refreshed in (client, host):
        assert refreshed.resolved_workspace == ws
        assert refreshed.project_trusted is trusted
        assert (refreshed.model == "local:test") is trusted
