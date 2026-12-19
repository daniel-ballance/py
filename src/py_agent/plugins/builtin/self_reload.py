"""Agent-initiated interactive reload. Manual reload remains available without this plugin."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import FunctionToolset

from py_agent.plugins.contracts import CoreCapability, PluginContext, PyPlugin
from py_agent.protocol import ReloadRequest


class SelfReloadPlugin(PyPlugin):
    name = "self_reload"
    description = "Let the agent request an interactive reload and continuation."

    def agent_capability(self, ctx: PluginContext) -> CoreCapability | None:
        if ctx.agent is None or ctx.agent.request_reload is None:
            return None
        return SelfReload(enqueue=ctx.agent.request_reload)


@dataclass(kw_only=True)
class SelfReload(AbstractCapability[None]):
    """First-class deferred capability exposing `self_reload` for live agent iteration."""

    enqueue: Callable[[ReloadRequest], None]
    id: str | None = "self_reload"
    description: str | None = (
        "Reload Py config, skills, YAML agents, plugins, and context in-place "
        "(or restart the Py process) after edits and automatically continue."
    )
    defer_loading: bool = True

    def get_toolset(self) -> FunctionToolset[None]:
        """Return the toolset providing the `self_reload` tool inside Code Mode."""
        enqueue = self.enqueue
        toolset: FunctionToolset[None] = FunctionToolset(id="self_reload")

        @toolset.tool_plain
        def self_reload(
            continuation: str,
            reason: str | None = None,
            expected_tools: list[str] | None = None,
            mode: Literal["reload", "restart"] = "reload",
        ) -> str:
            """Reload Py resources in-place or restart the process, then continue.

            Call after saving changes and running checks. Preserves conversation history.
            Use `mode="reload"` (default) for instant in-process reload, or `mode="restart"`
            to restart Py after editing Py's own Python source code.
            """
            cleaned_cont = continuation.strip()
            if len(cleaned_cont) == 0:
                msg = "Provide a non-empty continuation instruction."
                raise ValueError(msg)
            cleaned_reason = (
                reason.strip() if reason is not None and len(reason.strip()) > 0 else None
            )
            cleaned_tools = [t.strip() for t in (expected_tools or []) if len(t.strip()) > 0]
            enqueue(
                ReloadRequest(
                    continuation=cleaned_cont,
                    reason=cleaned_reason,
                    expected_tools=list(dict.fromkeys(cleaned_tools)),
                    mode=mode,
                )
            )
            return (
                f"Self-{mode} queued. Conversation preserved. After this turn settles, "
                "Py will reload resources, verify expected tools, and automatically continue."
            )

        _ = self_reload
        return toolset
