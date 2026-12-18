"""Slash-command routing for the Textual TUI, including /fork, /tree, /queue, /compact, /skill."""

import inspect
from collections.abc import Sequence
from dataclasses import dataclass

from py_agent.plugins import SlashCommand, TuiContribution
from py_agent.protocol import AgentRuntime

ACTIVE_TURN_BLOCKED_COMMANDS: frozenset[str] = frozenset({"new", "fork", "resume", "tree", "clear"})


@dataclass(slots=True)
class CommandAction:
    """Result of executing a slash command inside the TUI."""

    notice: str | None = None
    is_error: bool = False
    new_thread_id: str | None = None
    hydrate_thread: bool = False
    new_model: str | None = None
    new_reasoning: str | None = None
    new_theme: str | None = None
    submit_prompt: str | None = None
    submit_display: str | None = None
    open_tree: bool = False
    show_queue: bool = False
    clear_queue: bool = False
    clear_transcript: bool = False
    should_quit: bool = False


class SlashCommandRouter:
    """Dispatches built-in and plugin-supplied slash commands."""

    def __init__(self, contributions: Sequence[TuiContribution] = ()) -> None:
        self._plugin_commands: dict[str, SlashCommand] = {}
        for contrib in contributions:
            for cmd in contrib.commands:
                self._plugin_commands[cmd.name.lstrip("/")] = cmd

    def help_text(self) -> str:
        """Return formatted help for all built-in and plugin slash commands."""
        lines = [
            "Commands:",
            "  /help                     Show this help message",
            "  /new                      Start a fresh session thread",
            "  /sessions                 List persisted sessions and forks",
            "  /resume <thread>          Resume and hydrate a persisted session",
            "  /fork [label]             Fork the current session into a new branch",
            "  /tree                     Open the interactive session branch tree",
            "  /queue [clear]            Inspect or clear queued follow-up prompts",
            "  /compact                  Compact older tool results in this session",
            "  /skills                   List discovered skills",
            "  /agents                   List active and discovered YAML agent specs",
            "  /skill:<name> [args]      Invoke a skill with optional arguments",
            "  /model [spec]             Show or switch the active model",
            "  /reasoning [level]        Show or set reasoning effort for this model",
            "  /theme [name]             List or switch the active Textual theme",
            "  /clear                    Clear the transcript view",
            "  /quit                     Exit Py",
        ]
        lines.extend(
            f"  /{name:<24} {cmd.description}"
            for name, cmd in sorted(self._plugin_commands.items())
        )
        return "\n".join(lines)

    async def dispatch(
        self,
        raw_input: str,
        *,
        runtime: AgentRuntime,
        current_model: str,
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
        result = cmd.handler(arg)
        if inspect.isawaitable(result):
            result = await result
        return CommandAction(notice=result)

    async def _run_builtin(
        self,
        name: str,
        arg: str,
        *,
        runtime: AgentRuntime,
        current_model: str,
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
            case "sessions":
                action = await self._format_sessions(runtime)
            case "compact":
                action = await self._handle_compact(runtime, current_thread_id)
            case "fork":
                action = await self._handle_fork(runtime, current_thread_id, arg)
            case "resume":
                action = await self._handle_resume(runtime, arg)
            case "skill":
                skill_parts = arg.split(maxsplit=1)
                skill_name = skill_parts[0] if len(skill_parts) > 0 else ""
                skill_arg = skill_parts[1].strip() if len(skill_parts) > 1 else ""
                action = await self._invoke_skill(runtime, skill_name, skill_arg)
            case _:
                action = self._run_sync_builtin(
                    name,
                    arg,
                    runtime=runtime,
                    current_model=current_model,
                )
        return action

    def _run_sync_builtin(
        self,
        name: str,
        arg: str,
        *,
        runtime: AgentRuntime,
        current_model: str,
    ) -> CommandAction:
        static_actions = {
            "help": CommandAction(notice=self.help_text()),
            "tree": CommandAction(open_tree=True),
            "clear": CommandAction(clear_transcript=True),
            "quit": CommandAction(should_quit=True),
            "exit": CommandAction(should_quit=True),
        }
        if name in static_actions:
            return static_actions[name]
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
                action = self._handle_model(arg, current_model)
            case "reasoning":
                action = CommandAction(new_reasoning=arg)
            case "theme":
                action = CommandAction(new_theme=arg)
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

    async def _handle_fork(
        self,
        runtime: AgentRuntime,
        thread_id: str,
        label: str,
    ) -> CommandAction:
        if len(thread_id) == 0:
            return CommandAction(notice="No active session to fork.", is_error=True)
        try:
            result = await runtime.fork_session(
                thread_id,
                label=label if len(label) > 0 else None,
            )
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

    async def _handle_compact(self, runtime: AgentRuntime, thread_id: str) -> CommandAction:
        if len(thread_id) == 0:
            return CommandAction(notice="No active session to compact.", is_error=True)
        summary = await runtime.compact_session(thread_id)
        if not summary.compacted:
            return CommandAction(
                notice=(
                    f"Session {thread_id} is already compact ({summary.messages_before} messages)."
                )
            )
        return CommandAction(
            notice=(
                f"Compacted {thread_id}: cleared {summary.cleared_tool_returns} older tool "
                f"return(s) across {summary.messages_after} messages."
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

    async def _handle_resume(self, runtime: AgentRuntime, arg: str) -> CommandAction:
        if len(arg) == 0 or any(ch.isspace() for ch in arg):
            return CommandAction(notice="Usage: /resume <thread_id>", is_error=True)
        sessions = await runtime.list_sessions()
        if arg not in {item.thread_id for item in sessions}:
            return CommandAction(notice=f"Unknown session: {arg}", is_error=True)
        return CommandAction(
            notice=f"Resumed session: {arg}",
            new_thread_id=arg,
            hydrate_thread=True,
            clear_transcript=True,
        )

    def _handle_model(self, arg: str, current_model: str) -> CommandAction:
        if len(arg) == 0:
            return CommandAction(notice=f"Current model: {current_model}")
        return CommandAction(notice=f"Switched model to: {arg}", new_model=arg)


def apply_reasoning_command(
    requested: str,
    *,
    current: str,
    allowed: Sequence[str],
    model: str,
) -> tuple[str | None, str, bool]:
    """Validate `/reasoning [level]` against the active model's supported effort levels."""
    if len(allowed) == 0:
        return None, f"Model '{model}' does not support reasoning effort.", True
    supported_list = ", ".join(allowed)
    cleaned = requested.strip().lower()
    if len(cleaned) == 0:
        return None, f"Reasoning effort: {current} (supported: {supported_list})", False
    if cleaned not in allowed:
        return (
            None,
            f"Unsupported reasoning effort '{cleaned}' for {model}. Supported: {supported_list}",
            True,
        )
    return cleaned, f"Switched reasoning effort to: {cleaned}", False


def apply_theme_command(
    requested: str,
    *,
    current: str,
    available: Sequence[str],
) -> tuple[str | None, str, bool]:
    """Validate `/theme [name]` against Textual's registered themes."""
    cleaned = requested.strip()
    names = sorted(available)
    if len(cleaned) == 0:
        return None, f"Current theme: {current}\nAvailable: {', '.join(names)}", False
    if cleaned not in available:
        return None, f"Unknown theme: {cleaned}. Available: {', '.join(names)}", True
    return cleaned, f"Switched theme to: {cleaned}", False
