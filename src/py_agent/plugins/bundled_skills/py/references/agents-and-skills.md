# YAML Specialist Agents & Agent Skills

Project agents and skills require [project trust](configuration.md#project-trust). Children inherit the parent workspace decision.

## YAML Specialist Agents (`SubAgents`)

Py loads Pydantic AI `AgentSpec` YAML files in precedence order (first match by `name` wins):

1. Extra `agent_dirs` configured in `config.toml`
2. Project `<workspace>/.py/agents/*.yaml` (or `.yml`)
3. Global `~/.py/agents/*.yaml` (or `.yml`)
4. Active plugins’ `agents/` directories and explicit `agent_dirs`

### Metadata Extensions Supported by Py

Under `metadata:` in an agent YAML file:

- `read_only: true` — strips `shell` and restricts `FileSystem` to `read_file`, `list_files`, `grep`.
- `reasoning_effort: "high"` (or `false`, `"low"`, `"medium"`, `"xhigh"`, `"max"`) — overrides reasoning effort when running that agent.
- `subagent: false` — keeps the profile selectable via `py --agent <name>` without exposing it to the parent agent's `SubAgents` tool.

### How Delegation Works

Enable the optional `subagents` plugin with `py plugins enable subagents` and restart Py or run `/reload`. Leave `enable_subagents` enabled. Direct `py --agent reviewer` selection works independently.

- Load `sub_agents` with `load_capability` to expose the native Harness tools. A fresh `self` works without YAML. It uses the parent's bound capabilities including Code Mode. Specialists keep their own instructions and tools. The active profile is excluded from the specialist list. Use `py --agents` or `/agents` to inspect available profiles.
- Give `delegate_task` a self-contained task. Each child has an independent history and shares the workspace. Use `background=true` for independent work. Only the parent delegates. Children use `ask_parent` for clarifications. The parent can use `ask_user_question` when the `ask_user` plugin is active in an interactive turn. A conversation can run four tasks at once by default.
- Omit `model` on a new `self` task to inherit the active model and effort. A specialist's explicit YAML settings take precedence over these defaults. A named menu choice sets both model and effort for the delegation. Configure an optional `description` to guide selection.
- Inspect with `list_tasks` or `check_task`, steer with `message_task`, reply to questions with `answer_task` and stop with `cancel_task`. Resume a task with its ID and the same agent name to retain its history. The previous menu key is reused when omitted. A user-stopped task cannot be automatically resumed.
- `/subagents` lists tasks for this thread. `/subagents <id>` opens a separate read-only history. `/subagents cancel <id>` stops a running task. Unique ID prefixes work. `/fork` starts a separate task list. Deleting a session with the plugin enabled removes its saved tasks.

```toml
[plugins.subagents]
max_running_tasks = 4

[plugins.subagents.models."big brain"]
model = "claude:claude-fable-5-2"
reasoning_effort = "low"
description = "Difficult reviews"
```

See [../assets/specialist_agent.yaml](../assets/specialist_agent.yaml) for a ready-to-use template.

## Agent Skills (`SKILL.md`)

The default `skills` plugin loads skills in precedence order (first match by directory/frontmatter `name` wins):

1. Extra `skill_dirs` configured in `config.toml`
2. Project `<workspace>/.py/skills/<name>/SKILL.md`
3. Project `<workspace>/.agents/skills/<name>/SKILL.md`
4. Global `~/.py/skills/<name>/SKILL.md`
5. Bundled skills shipped by Py (including this `py` skill) and active plugins’ `skills/` directories or explicit `skill_dirs`

### Skill Anatomy

```text
my-skill/
├── SKILL.md          # YAML frontmatter (`name`, `description`, optional `user-invocable`) + concise guide
├── references/       # Detailed docs loaded only when needed
└── assets/           # Copy-paste templates, config files, scripts
```

- All discovered skills are deferred behind `load_capability` so turn 1 stays lean.
- Users can also invoke any skill directly from the TUI via `/skill:<name> [arguments]`.
- Run `/reload` (or `self_reload`) after adding or editing a skill to refresh discovery immediately.
