"""Optional Harness skills and catalog shared by the agent, CLI and TUI."""

from collections.abc import Sequence
from pathlib import Path

lazy from pydantic_ai.workspaces import LocalWorkspaceBackend
lazy from pydantic_ai_harness import Skills
lazy from pydantic_ai_harness.skills import SkillCatalog

from py_agent.config import PySettings
from py_agent.plugins.contracts import PluginContext, PyPlugin
from py_agent.plugins.registry import PluginRegistry
from py_agent.protocol import SkillSummary


class SkillsPlugin(PyPlugin):
    name = "skills"
    description = "Project, user, plugin and bundled skills."

    def agent_capability(self, ctx: PluginContext) -> Skills:
        return build_skills_capability(ctx.settings, extra_dirs=ctx.skill_dirs)


def _merge_dirs(base: Sequence[Path], extra: Sequence[Path]) -> tuple[Path, ...]:
    return tuple(dict.fromkeys(p.expanduser().resolve() for p in (*base, *extra)))


def build_skills_capability(
    settings: PySettings,
    *,
    extra_dirs: Sequence[Path] = (),
) -> Skills:
    """Create the configured Harness Skills capability for Py's skill directories."""
    return Skills(
        directories=_merge_dirs(settings.resolved_skill_dirs, extra_dirs),
        missing_directories="skip",
        duplicate_names="keep_first",
    )


async def load_skill_catalog(
    settings: PySettings,
    *,
    extra_dirs: Sequence[Path] = (),
) -> SkillCatalog:
    """Load the SkillCatalog from the resolved workspace and skill directories."""
    skills = build_skills_capability(settings, extra_dirs=extra_dirs)
    backend = LocalWorkspaceBackend(settings.resolved_workspace)
    return await skills.load(backend)


def discover_skill_names(
    settings: PySettings,
    *,
    extra_dirs: Sequence[Path] = (),
) -> list[str]:
    """Scan configured skill directories and return deduplicated skill names."""
    names: list[str] = []
    seen: set[str] = set()
    for root in _merge_dirs(settings.resolved_skill_dirs, extra_dirs):
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and (entry / "SKILL.md").is_file() and entry.name not in seen:
                seen.add(entry.name)
                names.append(entry.name)
    return names


class SkillIndex:
    """Expose the same skill sources to UI and CLI consumers as the enabled capability."""

    def __init__(self, settings: PySettings, plugins: PluginRegistry) -> None:
        self._settings = settings
        self.enabled = any(isinstance(plugin, SkillsPlugin) for plugin in plugins.plugins)
        self._dirs = plugins.skill_dirs
        self.names = discover_skill_names(settings, extra_dirs=self._dirs) if self.enabled else []

    async def summaries(self) -> list[SkillSummary]:
        if not self.enabled:
            return []
        catalog = await load_skill_catalog(self._settings, extra_dirs=self._dirs)
        self.names = [s.name for s in catalog.skills if s.user_invocable]
        return [
            SkillSummary(name=s.name, description=s.description, user_invocable=s.user_invocable)
            for s in catalog.skills
        ]

    async def render(self, skill_name: str, arguments: str) -> str:
        if not self.enabled:
            msg = "Skills plugin is disabled."
            raise LookupError(msg)
        catalog = await load_skill_catalog(self._settings, extra_dirs=self._dirs)
        for skill in catalog.skills:
            if skill.name == skill_name:
                if not skill.user_invocable:
                    msg = f"Skill '{skill_name}' is not user-invocable."
                    raise ValueError(msg)
                return skill.render(arguments)
        msg = f"Unknown skill: {skill_name}"
        raise LookupError(msg)
