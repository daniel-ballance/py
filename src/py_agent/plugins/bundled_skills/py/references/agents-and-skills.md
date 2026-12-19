# YAML Specialist Agents & Agent Skills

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

- With the `subagents` plugin enabled, when eligible YAML specs exist and `enable_subagents = true`, Py attaches Harness `SubAgents` with `defer_loading=True` (`id="sub_agents"`).
- On turn 1, the main agent sees a single compact deferred entry listing available specialist names and loads `delegate_task` on demand via `load_capability(id="sub_agents")`.
- Inspect discovered agents anytime with `py --agents` (CLI) or `/agents` (TUI), or launch directly into one with `py --agent reviewer`.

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
