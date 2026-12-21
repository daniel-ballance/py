"""Harness permission policy models and MCP approval gate for PermissionsPlugin."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import ApprovalRequired, RunContext, UserError
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness.permissions import (
    DEFAULT_ASK_COMMANDS,
    PermissionMode,
    PermissionRule,
    Permissions,
    PermissionVerdict,
)

from py_agent.plugins.contracts import PluginContext

_MODES: tuple[PermissionMode, ...] = ("full", "auto", "read-only")


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    verdict: PermissionVerdict
    tools: Literal["all"] | list[str] = "all"
    command: str | None = None
    args: dict[str, str] = Field(default_factory=dict)
    reason: str | None = None

    def build(self) -> PermissionRule[None]:
        return PermissionRule(
            self.verdict, tools=self.tools, command=self.command, args=self.args, reason=self.reason
        )


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    mode: PermissionMode = "auto"
    max_mode: PermissionMode = "full"
    rules: list[Rule] = Field(default_factory=list)
    managed_rules: list[Rule] = Field(default_factory=list)
    protected_paths: list[str] = Field(default_factory=list)
    protected_commands: list[str] = Field(default_factory=list)
    ask_commands: list[str] = Field(default_factory=lambda: list(DEFAULT_ASK_COMMANDS))

    @property
    def effective(self) -> PermissionMode:
        return max(self.mode, self.max_mode, key=_MODES.index)

    @classmethod
    def resolve(cls, ctx: PluginContext) -> Policy:
        project = cls.model_validate(dict(ctx.config))
        if ctx.settings.global_permissions is None:
            return project
        policy = cls.model_validate(ctx.settings.global_permissions)
        if "mode" in project.model_fields_set:
            policy.mode = max(policy.mode, project.mode, key=_MODES.index)
        policy.max_mode = max(policy.max_mode, project.max_mode, key=_MODES.index)
        policy.rules.extend(r for r in project.rules if r.verdict != "allow")
        policy.managed_rules.extend(r for r in project.managed_rules if r.verdict != "allow")
        policy.protected_paths.extend(project.protected_paths)
        policy.protected_commands.extend(project.protected_commands)
        if "ask_commands" in project.model_fields_set:
            policy.ask_commands.extend(project.ask_commands)
        return policy

    def build(self) -> Permissions[None]:
        if self.effective == "full" and (self.protected_paths or self.protected_commands):
            msg = "Protected paths and commands require auto or read-only permissions."
            raise ValueError(msg)
        try:
            return Permissions(
                self.mode,
                max_mode=self.max_mode,
                rules=[rule.build() for rule in self.rules],
                managed_rules=[rule.build() for rule in self.managed_rules],
                protected_paths=self.protected_paths,
                protected_commands=self.protected_commands,
                ask_commands=self.ask_commands,
            )
        except UserError as exc:
            raise ValueError(str(exc)) from exc


class McpApproval(AbstractCapability[None]):
    """Harness modes cover shell and file writes. Treat unknown MCP calls as effectful."""

    def __init__(self, policy: Policy) -> None:
        super().__init__()
        self.allowed = [
            rule.args
            for rule in (*policy.rules, *policy.managed_rules)
            if rule.verdict == "allow"
            and rule.tools == ["mcp_call"]
            and rule.command is None
            and rule.args.keys() == {"server", "tool"}
        ]

    async def before_tool_execute(
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, object],
    ) -> dict[str, object]:
        _ = tool_def
        if call.tool_name == "mcp_call" and not ctx.tool_call_approved:
            pair = {"server": args.get("server"), "tool": args.get("tool")}
            if pair not in self.allowed:
                raise ApprovalRequired(metadata={"reason": "MCP tools can have side effects."})
        return args
