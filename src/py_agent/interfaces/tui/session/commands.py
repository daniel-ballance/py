"""Slash-command routing for the Textual TUI, including Pi-style modals and reload."""

import inspect
from collections.abc import Sequence
from dataclasses import dataclass

from py_agent.interfaces.tui.chrome.plugin_view import inspect_plugins
from py_agent.interfaces.tui.keys.hotkeys import format_hotkeys_reference
from py_agent.interfaces.tui.modals.model_modal import ModelSelectionResult
from py_agent.interfaces.tui.session.extensions import index_commands
from py_agent.interfaces.tui.session.ops import (
    HELP_BUILTIN_LINES,
    apply_reasoning_command,
    apply_theme_command,
)
from py_agent.plugins import SlashCommand, TuiExtension
from py_agent.plugins.inventory import PluginInventory
from py_agent.protocol import AgentRuntime

ACTIVE_TURN_BLOCKED_COMMANDS: frozenset[str] = frozenset(
    {"new", "fork", "resume", "tree", "clear", "reload", "compact"}
)


@dataclass(slots=True)
class CommandAction:
    """Result of executing a slash command inside the TUI."""

    notice: str | None = None
    is_error: bool = False
    new_thread_id: str | None = None
    hydrate_thread: bool = False
    open_model_picker: str | None = None
    open_scoped_models: bool = False
    open_thinking_picker: bool = False
    open_session_picker: bool = False
    new_reasoning: str | None = None
    new_theme: str | None = None
    new_session_label: str | None = None
    submit_prompt: str | None = None
    submit_display: str | None = None
    open_tree: bool = False
    show_queue: bool = False
    clear_queue: bool = False
    show_session_stats: bool = False
    copy_last_assistant: bool = False
    export_path: str | None = None
    open_trust: bool = False
    trigger_reload: bool = False
    clear_transcript: bool = False
    should_quit: bool = False


class SlashCommandRouter:
    """Dispatches built-in and plugin-supplied slash commands."""

    def __init__(self, contributions: Sequence[TuiExtension] = ()) -> None:
        self._plugin_commands: dict[str, SlashCommand] = {}
        self.client_inventory: PluginInventory | None = None
        self.skills_enabled = True
        self.hotkeys = format_hotkeys_reference()
        self.set_contributions(contributions)

    def set_contributions(self, contributions: Sequence[TuiExtension]) -> None:
        """Replace plugin slash commands (used at startup and on `/reload`)."""
        self._plugin_commands = index_commands(contributions)

    def help_text(self) -> str:
        """Return formatted help for all built-in and plugin slash commands."""
        lines = [line for line in HELP_BUILTIN_LINES if self.skills_enabled or "/skill" not in line]
        lines.extend(
            f"  /{name:<24} {cmd.description.rstrip('.')}"
            for name, cmd in sorted(self._plugin_commands.items())
        )
        return "\n".join(lines)

    async def dispatch(
        self,
        raw_input: str,
        *,
        runtime: AgentRuntime,
        current_model: str | ModelSelectionResult,
        current_thread_id: str = "",
        is_active: bool = False,
    ) -> CommandAction:
        """Parse and execute a slash command starting with '/'."""
        body = raw_input[1:].strip()
        if len(body) == 0:
            return CommandAction(notice=self.help_text())
        parts = body.split(maxsplit=1)
        head = parts[0]
        arg = parts[1].strip() if len(parts) > 1 else ""

        if head.lower().startswith("skill:"):
            skill_name = head[len("skill:") :].strip()
            return await self._invoke_skill(runtime, skill_name, arg)

        name = head.lower()
        if is_active and name in ACTIVE_TURN_BLOCKED_COMMANDS:
            return CommandAction(
                notice="Wait for or cancel the active run first.",
                is_error=True,
            )
        if name in self._plugin_commands:
            return await self._run_plugin_command(self._plugin_commands[name], arg)
        return await self._run_builtin(
            name,
            arg,
            runtime=runtime,
            current_model=current_model,
            current_thread_id=current_thread_id,
        )

    async def _run_plugin_command(self, cmd: SlashCommand, arg: str) -> CommandAction:
        try:
            result = cmd.handler(arg)
            if inspect.isawaitable(result):
                result = await result
        except (RuntimeError, OSError, ValueError, LookupError) as exc:
            return CommandAction(notice=str(exc), is_error=True)
        return CommandAction(notice=result)

    async def _run_builtin(
        self,
        name: str,
        arg: str,
        *,
        runtime: AgentRuntime,
        current_model: str | ModelSelectionResult,
        current_thread_id: str,
    ) -> CommandAction:
        match name:
            case "new":
                thread_id = await runtime.new_session()
                action = CommandAction(
                    notice=f"Started new session: {thread_id}",
                    new_thread_id=thread_id,
                    clear_transcript=True,
                )
            case "plugins":
                notice = await inspect_plugins(runtime, current_thread_id, self.client_inventory)
                action = CommandAction(notice=notice)
            case "sessions":
                action = await self._format_sessions(runtime)
            case "compact":
                action = await self._handle_compact(runtime, current_thread_id, arg, current_model)
            case "fork":
                action = await self._handle_fork(runtime, current_thread_id, arg)
            case "resume":
                action = await self._handle_resume(runtime, arg, current_thread_id)
            case "name":
                action = await self._handle_name(runtime, current_thread_id, arg)
            case "skill":
                skill_parts = arg.split(maxsplit=1)
                skill_name = skill_parts[0] if len(skill_parts) > 0 else ""
                skill_arg = skill_parts[1].strip() if len(skill_parts) > 1 else ""
                action = await self._invoke_skill(runtime, skill_name, skill_arg)
            case _:
                action = self._run_sync_builtin(name, arg, runtime)
        return action

    def _run_sync_builtin(self, name: str, arg: str, runtime: AgentRuntime) -> CommandAction:
        static_actions = {
            "help": CommandAction(notice=self.help_text()),
            "hotkeys": CommandAction(notice=self.hotkeys),
            "tree": CommandAction(open_tree=True),
            "scoped-models": CommandAction(open_scoped_models=True),
            "scoped-model": CommandAction(open_scoped_models=True),
            "session": CommandAction(show_session_stats=True),
            "copy": CommandAction(copy_last_assistant=True),
            "trust": CommandAction(open_trust=True),
            "reload": CommandAction(trigger_reload=True),
            "clear": CommandAction(clear_transcript=True),
            "quit": CommandAction(should_quit=True),
            "exit": CommandAction(should_quit=True),
        }
        if name in static_actions:
            return static_actions[name]
        return self._run_arg_builtin(name, arg, runtime)

    def _run_arg_builtin(self, name: str, arg: str, runtime: AgentRuntime) -> CommandAction:
        match name:
            case "queue":
                action = CommandAction(clear_queue=arg.lower() == "clear", show_queue=True)
            case "skills":
                skills = runtime.list_skills()
                summary = ", ".join(skills) if len(skills) > 0 else "None discovered."
                action = CommandAction(notice=f"Skills: {summary}")
            case "agents":
                info = runtime.session_info("")
                listed = (
                    ", ".join(info.available_agents)
                    if len(info.available_agents) > 0
                    else "none in .py/agents/"
                )
                action = CommandAction(
                    notice=f"Active agent: {info.agent_name} | YAML agents: {listed}"
                )
            case "model":
                action = CommandAction(open_model_picker=arg)
            case "thinking":
                action = (
                    CommandAction(open_thinking_picker=True)
                    if len(arg) == 0
                    else CommandAction(new_reasoning=arg)
                )
            case "reasoning":
                action = CommandAction(new_reasoning=arg)
            case "theme":
                action = CommandAction(new_theme=arg)
            case "export":
                action = CommandAction(export_path=arg)
            case _:
                action = CommandAction(
                    notice=f"Unknown command: /{name}. Try /help.", is_error=True
                )
        return action

    async def _invoke_skill(
        self,
        runtime: AgentRuntime,
        skill_name: str,
        arguments: str,
    ) -> CommandAction:
        if len(skill_name) == 0:
            return CommandAction(notice="Usage: /skill:<name> [arguments]", is_error=True)
        try:
            rendered = await runtime.render_skill_prompt(skill_name, arguments)
        except (LookupError, ValueError) as exc:
            return CommandAction(notice=str(exc), is_error=True)
        label = (
            f"/skill:{skill_name}" if len(arguments) == 0 else f"/skill:{skill_name} {arguments}"
        )
        return CommandAction(submit_prompt=rendered, submit_display=label)

    async def _handle_name(
        self,
        runtime: AgentRuntime,
        thread_id: str,
        arg: str,
    ) -> CommandAction:
        if len(thread_id) == 0:
            return CommandAction(notice="No active session to name.", is_error=True)
        if len(arg) == 0:
            info = runtime.session_info(thread_id)
            current = info.session_label or "(unnamed)"
            return CommandAction(notice=f"Session name: {current}")
        try:
            summary = await runtime.catalog.rename_session(thread_id, arg)
        except ValueError as exc:
            return CommandAction(notice=str(exc), is_error=True)
        return CommandAction(
            notice=f"Named session: {summary.label}",
            new_session_label=summary.label,
        )

    async def _handle_fork(
        self,
        runtime: AgentRuntime,
        thread_id: str,
        label: str,
    ) -> CommandAction:
        if len(thread_id) == 0:
            return CommandAction(notice="No active session to fork.", is_error=True)
        try:
            result = await runtime.fork_session(thread_id, label=label if len(label) > 0 else None)
        except LookupError as exc:
            return CommandAction(notice=str(exc), is_error=True)
        suffix = f" [{result.label}]" if result.label is not None else ""
        return CommandAction(
            notice=(
                f"Forked {result.parent_thread_id} -> {result.thread_id}{suffix} "
                f"({result.message_count} messages)"
            ),
            new_thread_id=result.thread_id,
            hydrate_thread=True,
            clear_transcript=True,
        )

    async def _handle_compact(
        self, runtime: AgentRuntime, thread_id: str, focus: str, model: str | ModelSelectionResult
    ) -> CommandAction:
        if len(thread_id) == 0:
            return CommandAction(notice="No active session to compact.", is_error=True)
        try:
            choice = ModelSelectionResult(model) if isinstance(model, str) else model
            summary = await runtime.compact_session(
                thread_id,
                focus=focus or None,
                model_override=choice.spec or None,
                fast_mode=choice.fast_mode,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            return CommandAction(notice=f"Compaction failed: {exc}", is_error=True)
        if not summary.compacted:
            return CommandAction(
                notice=(
                    f"Session {thread_id} is already compact ({summary.messages_before} messages)."
                )
            )
        if summary.messages_before == summary.messages_after:
            return CommandAction(
                notice=f"Context compacted. Kept {summary.messages_after} messages."
            )
        return CommandAction(
            notice=(
                f"Compacted {thread_id} from {summary.messages_before} "
                f"to {summary.messages_after} messages."
            )
        )

    async def _format_sessions(self, runtime: AgentRuntime) -> CommandAction:
        sessions = await runtime.list_sessions()
        if len(sessions) == 0:
            return CommandAction(notice="No persisted sessions yet.")
        lines = ["Persisted sessions:"]
        for item in sessions[:20]:
            lineage = (
                f"  ↳ fork of {item.parent_thread_id}" if item.parent_thread_id is not None else ""
            )
            tag = f" [{item.label}]" if item.label is not None else ""
            run_word = "run" if item.run_count == 1 else "runs"
            lines.append(f"  {item.thread_id}{tag} ({item.run_count} {run_word}){lineage}")
        return CommandAction(notice="\n".join(lines))

    async def _handle_resume(self, runtime: AgentRuntime, arg: str, current: str) -> CommandAction:
        if len(arg) == 0:
            return CommandAction(open_session_picker=True)
        if arg == current:
            return CommandAction(notice=f"Already in session: {current}")
        if any(ch.isspace() for ch in arg):
            return CommandAction(notice="Usage: /resume [thread_id]", is_error=True)
        sessions = await runtime.list_sessions()
        if arg not in {item.thread_id for item in sessions}:
            return CommandAction(notice=f"Unknown session: {arg}", is_error=True)
        return CommandAction(
            notice=f"Resumed session: {arg}",
            new_thread_id=arg,
            hydrate_thread=True,
            clear_transcript=True,
        )


__all__ = [
    "ACTIVE_TURN_BLOCKED_COMMANDS",
    "CommandAction",
    "SlashCommandRouter",
    "apply_reasoning_command",
    "apply_theme_command",
]
