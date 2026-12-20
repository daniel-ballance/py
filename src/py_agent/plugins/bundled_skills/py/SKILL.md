---
name: py
description: Configure, customize, and extend Py (`py`) — `~/.py/` and `.py/` config, `PyPlugin` extensions (agent capabilities + TUI hooks), drop-in plugins, skills, YAML subagents, MCP servers, providers, and live `/reload` / `self_reload`.
---

# Py (`py`) Operating & Extension Guide

Py is a Python 3.15 + Pydantic AI + Pydantic AI Harness + AG-UI 1.0 + Textual TUI coding agent.
It mirrors Pi's layered `~/.py/` (global) -> `.py/` (project) convention so customizations work
globally across repos or locally per workspace, with project files taking precedence.

Project settings, plugins, skills, YAML agents and MCP servers require [project trust](references/configuration.md#project-trust). The operator manages it with `/trust` or `py trust`. Reloads keep the startup decision. If project resources are skipped, explain how the operator can review the folder and restart Py.

## Directory Hierarchy (`~/.py/` -> `.py/`)

| Path | Scope | Purpose |
|---|---|---|
| `~/.py/config.toml` -> `.py/config.toml` | Global -> Project | Model, thinking, scoped models, theme, plugins, MCP |
| `~/.py/plugins/*.py` -> `.py/plugins/*.py` | Global -> Project | Drop-in `PyPlugin` extensions (hot-reloaded on `/reload`) |
| `~/.py/skills/<name>/SKILL.md` -> `.py/skills/` & `.agents/skills/` | Global -> Project | Deferred Agent Skills (`load_capability` & `/skill:<name>`) |
| `~/.py/agents/*.yaml` -> `.py/agents/*.yaml` | Global -> Project | Declarative YAML specialist agents & deferred `SubAgents` |
| `~/.py/AGENTS.md` -> `AGENTS.md` | Global -> Project | Global and trusted workspace instructions via `RepoContext` |
| `~/.py/auth/` | Global | Owner-only (`0600`) subscription credential fallback |
| `~/.py/sessions/<path>-<hash>/` | Per workspace | `sessions.db` conversation & branch history, `plans.db` and subagent transcripts, kept outside the project |

Override the global root directory with `PY_HOME=/custom/path`.

## Quick Reference Map

Load only the reference you need:

- **[references/plugins.md](references/plugins.md)** — Authoring `PyPlugin` classes (`agent_capability`, `tui_extension`, `interface_extension`), `[plugins.<name>]` config, drop-in `.py/plugins/` vs entry points, bundled skills/agents, and live `/reload` + `self_reload`.
- **[references/configuration.md](references/configuration.md)** — Full `config.toml` schema, precedence rules (`global < project < PY_* env < CLI`), MCP server config, and `py plugins` CLI.
- **[references/agents-and-skills.md](references/agents-and-skills.md)** — Writing YAML specialist subagents (`read_only`, `reasoning_effort`, `--agent`) and custom `SKILL.md` skills.
- **[references/providers-and-tui.md](references/providers-and-tui.md)** — Subscription & API-key providers (`openai-codex:`, `claude:`, `google-ai:`, `x:`), TUI slash commands, keybindings, and `--serve`/`--connect` remote AG-UI mode.

## Starter Templates (`assets/`)

- **[assets/minimal_tui_plugin.py.example](assets/minimal_tui_plugin.py.example)** — Copy to `.py/plugins/hello.py` for a 15-line TUI slash command + footer badge plugin.
- **[assets/hybrid_plugin.py.example](assets/hybrid_plugin.py.example)** — Copy to `.py/plugins/notes.py` for a deferred `AbstractCapability` (Code Mode tool) paired with TUI commands, tool renderer, and `[plugins.notes]` config.
- **[assets/specialist_agent.yaml](assets/specialist_agent.yaml)** — Copy to `.py/agents/reviewer.yaml` for a read-only specialist subagent.
- **[assets/config.example.toml](assets/config.example.toml)** — Annotated starter for `~/.py/config.toml` or `.py/config.toml`.

## Live Self-Iteration Workflow

1. Edit or create a file under `.py/plugins/`, `.py/skills/`, `.py/agents/`, or `.py/config.toml`.
2. In the TUI, run `/reload`. With the optional `self_reload` plugin enabled, the agent can call `load_capability(id="self_reload")` and then `await self_reload(continuation="...", reason="...", expected_tools=[...])` inside `run_code`.
3. Use `mode="reload"` (default) for instant in-process reloads of config, drop-in plugins, skills, agents, and MCP; use `mode="restart"` after editing Py's own Python source code.
