"""Agent-initiated interactive reload. Manual reload remains available without this plugin."""

from py_agent.plugins.contracts import CoreCapability, PluginContext, PyPlugin
lazy from py_agent.plugins.builtin.self_reload_capability import SelfReload


class SelfReloadPlugin(PyPlugin):
    name = "self_reload"
    description = "Let the agent request an interactive reload and continuation."

    def agent_capability(self, ctx: PluginContext) -> CoreCapability | None:
        if ctx.agent is None or ctx.agent.request_reload is None:
            return None
        return SelfReload(enqueue=ctx.agent.request_reload)


__all__ = ["SelfReload", "SelfReloadPlugin"]
