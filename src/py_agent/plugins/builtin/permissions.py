"""Optional Harness tool policy. Keep the nested tools in Code Mode."""

from collections.abc import Sequence

lazy from pydantic_ai_harness import DenyUnanswered
lazy from pydantic_ai_harness.permissions import DEFAULT_ASK_COMMANDS

from py_agent.plugins.contracts import CoreCapability, PluginContext, PyPlugin
from py_agent.protocol import PanelSpec, PanelView
lazy from py_agent.plugins.approvals import InteractiveApprovals
lazy from py_agent.plugins.builtin.approvals import handle_approvals
lazy from py_agent.plugins.builtin.permissions_policy import McpApproval, Policy, Rule


class PermissionsPlugin(PyPlugin):
    name = "permissions"
    description = "Apply Harness permissions to tools and request human approval."
    panel = PanelSpec(
        command="permissions",
        description="Inspect the effective tool policy.",
        live_commands=True,
    )

    def agent_capabilities(self, ctx: PluginContext) -> Sequence[CoreCapability]:
        policy = Policy.resolve(ctx)
        caps: list[CoreCapability] = [policy.build()]
        if policy.effective != "full":
            caps.append(McpApproval(policy))
        caps.append(InteractiveApprovals(handle_approvals))
        if ctx.agent is not None:
            ctx.agent.tool_notes.append(f"Permissions · {policy.effective} (/permissions)")
            ctx.agent.child_capabilities.extend(caps)
        return [*caps, DenyUnanswered()]

    async def session_panel(self, ctx: PluginContext, thread_id: str, argument: str) -> PanelView:
        _ = thread_id
        if argument:
            msg = "Usage: /permissions"
            raise ValueError(msg)
        policy = Policy.resolve(ctx)
        lines = [
            f"Permissions · {policy.effective} (mode {policy.mode}, maximum {policy.max_mode})"
        ]
        if ctx.settings.global_permissions is not None:
            lines.append("Global policy enforced. Projects can only add restrictions.")
        if policy.effective != "full":
            lines.append("MCP calls require approval unless explicitly allowed by server and tool.")
        if policy.effective == "read-only":
            lines.append("Ask before shell commands and file writes unless a rule permits them.")
        if policy.effective == "auto":
            if tuple(policy.ask_commands) == DEFAULT_ASK_COMMANDS:
                lines.append(
                    "Harness prompts for risky commands such as git push, rm -rf and curl."
                )
            else:
                lines.append("Command patterns · " + (", ".join(policy.ask_commands) or "none"))
        lines.append("Unanswered requests are denied. Remembered decisions end on reload.")
        for label, entries in (
            ("Protected paths", policy.protected_paths),
            ("Protected commands", policy.protected_commands),
        ):
            if entries:
                lines.append(f"{label} · {', '.join(entries)}")
        for label, rules in (("Managed", policy.managed_rules), ("Rule", policy.rules)):
            lines.extend(f"{label} · {r.model_dump_json(exclude_defaults=True)}" for r in rules)
        return PanelView(notice="\n".join(lines))


__all__ = ["McpApproval", "PermissionsPlugin", "Policy", "Rule"]
