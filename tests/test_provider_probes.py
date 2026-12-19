"""Offline checks for the opt-in subscription runner's selection and isolation."""

from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("scripts.verify_providers")


def test_live_selection_requires_a_discovered_subscription_model(probes: ModuleType) -> None:
    assert probes.select_model("x", "", ["other", "grok-4.7"]) == "grok-4.7"
    assert probes.select_model("x", "other", ["other"]) == "other"
    with pytest.raises(probes.ProbeError, match="No live models"):
        probes.select_model("x", "", [])
    with pytest.raises(probes.ProbeError, match="missing"):
        probes.select_model("x", "absent", ["grok-4.7"])
    with pytest.raises(probes.ProbeError, match="No known model"):
        probes.select_model("x", "", ["other"])


def test_provider_probes_omit_personal_context_and_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probes: ModuleType
) -> None:
    home = tmp_path / "py-home"
    (home / "agents").mkdir(parents=True)
    (home / "AGENTS.md").write_text("do not send")
    monkeypatch.setenv("PY_HOME", str(home))
    settings = probes.probe_settings(tmp_path, "openai-codex", "gpt-6.3-astra")
    assert not settings.resolved_global_context_files
    assert not settings.agent_roots()
    assert not settings.shell_tools
    assert settings.filesystem_tools == ("read_file",)
    assert settings.enabled_plugins == ("chatgpt", "subagents", "web")
    assert settings.model_overrides == {}
    assert settings.resolved_session_db.is_relative_to(tmp_path)


async def test_probe_failure_removes_workspace_and_continues(
    monkeypatch: pytest.MonkeyPatch,
    probes: ModuleType,
) -> None:
    root = Path.cwd()
    workspaces = []

    async def simulate(target: str) -> bool:
        workspaces.append(Path.cwd())
        assert Path.cwd() != root
        return target != "claude"

    monkeypatch.setattr(probes, "verify", simulate)
    monkeypatch.setattr(probes.os, "environ", {"PY_MODEL": "fake", "PY_HOME": "home"})
    assert await probes.main(["claude", "x", "x"]) == 1
    assert Path.cwd() == root
    assert len(set(workspaces)) == 2
    assert not any(workspace.exists() for workspace in workspaces)
    assert "PY_MODEL" not in probes.os.environ
    assert probes.os.environ["PY_HOME"] == "home"


async def test_planned_providers_emits_checks_xml_only_on_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probes: ModuleType,
) -> None:
    async def ok(target: str) -> bool:
        return target == "x"

    monkeypatch.setattr(probes, "verify", ok)
    monkeypatch.setattr(
        probes.os,
        "environ",
        {
            "SLOP_GUARD_EVIDENCE": str(tmp_path),
            "SLOP_GUARD_PLAN": '{"checks": ["live_provider_subscriptions"]}',
        },
    )
    assert await probes.main(["--planned", "claude"]) == 1
    assert not (tmp_path / "checks.xml").exists()
    assert await probes.main(["--planned", "x"]) == 0
    xml = (tmp_path / "checks.xml").read_text(encoding="utf-8")
    assert 'name="live_provider_subscriptions"' in xml


def test_live_runner_feature_map_and_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    runner = import_module("verification.live.runner")
    flows = runner.validate_feature_map()
    assert len(flows) == len(runner.FLOW_REGISTRY)
    assert runner.select_flow_ids(
        requested=["tui_pty_boot_resize_quit,tui_svg_state_gallery"], planned=False
    ) == ["tui_pty_boot_resize_quit", "tui_svg_state_gallery"]
    monkeypatch.setenv("SLOP_GUARD_PLAN", '{"checks": ["connected_workspaces"]}')
    assert runner.select_flow_ids(requested=[], planned=True) == ["connected_workspaces"]
    monkeypatch.setenv("SLOP_GUARD_EVIDENCE", str(tmp_path))
    runner.emit_checks_xml({"connected_workspaces": {"passed": True}}, ["connected_workspaces"])
    assert 'name="connected_workspaces"' in (tmp_path / "checks.xml").read_text(encoding="utf-8")
