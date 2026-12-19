"""Share one read-only operation between an agent tool and a terminal command."""

import asyncio
import tomllib
from pathlib import Path

lazy from pydantic_ai.capabilities import Toolset
lazy from pydantic_ai.toolsets import FunctionToolset

from py_agent.plugins import CoreCapability, PluginContext, PyPlugin
from py_agent.protocol import PanelSpec, PanelView


def _summary(ctx: PluginContext) -> str:
    path = ctx.workspace / "pyproject.toml"
    try:
        with path.open("rb") as stream:
            project = tomllib.load(stream).get("project")
    except FileNotFoundError:
        return "No pyproject.toml in the workspace root."
    except OSError, ValueError:
        return "Could not read pyproject.toml. Check its permissions and TOML syntax."
    if not isinstance(project, dict):
        return "No [project] table in pyproject.toml."

    name = project.get("name", "Unnamed project")
    version = project.get("version", "unspecified")
    dynamic = project.get("dynamic")
    if isinstance(dynamic, list) and "version" in dynamic:
        version = "dynamic"
    python = project.get("requires-python", "unspecified")
    lines = [f"{name} · version {version}", f"Requires Python {python}"]
    extras = project.get("optional-dependencies")
    if ctx.config.get("show_extras", True) and isinstance(extras, dict) and extras:
        lines.append(f"Extras · {', '.join(sorted(extras))}")
    return "\n".join(lines)


class ProjectInfoPlugin(PyPlugin):
    name = "project_info"
    description = "Inspect Python project metadata with /project-info or Code Mode."
    resource_root = Path(__file__).parent
    panel = PanelSpec(command="project-info", description="Show Python package metadata")

    def agent_capability(self, ctx: PluginContext) -> CoreCapability:
        def project_info() -> str:
            """Read the workspace's Python package name, version, Python requirement and extras."""
            return _summary(ctx)

        return Toolset(
            FunctionToolset[None]([project_info]),
            id=self.name,
            description="Inspect package metadata from the workspace's pyproject.toml.",
            defer_loading=True,
        )

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        _ = thread_id, argument
        return PanelView(notice=await asyncio.to_thread(_summary, ctx))
