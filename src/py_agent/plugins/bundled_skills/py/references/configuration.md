# Py Configuration Reference

Py merges configuration from lowest to highest precedence:

1. Built-in `PySettings` defaults
2. Global `~/.py/config.toml` (override root via `PY_HOME`; legacy `~/.config/py/config.toml` is read if `~/.py/config.toml` does not exist)
3. Project `<workspace>/.py/config.toml`
4. Environment variables prefixed with `PY_` (for example `PY_MODEL`, `PY_REASONING_EFFORT`, `PY_THEME`)
5. Explicit CLI flags (`-m/--model`, `--reasoning`, `-w/--workspace`, `--agent`)

Nested `[mcp_servers.<name>]` and `[plugins.<name>]` tables deep-merge across global and project files so project config can add or override individual keys without erasing global entries.

## `config.toml` Keys

| Key | Type | Default | Description |
|---|---|---|---|
| `model` | `str` | `"openai-codex:gpt-6.3-astra"` | Default `<provider>:<model>` spec |
| `reasoning_effort` | `str \| bool` | `"low"` | `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`, `"minimal"`, or `false` |
| `hide_thinking` | `bool` | `false` | Collapse thinking blocks to a 1-line label by default (`Ctrl+T` / `/thinking hide\|show`) |
| `fold_shell_into_code_mode` | `bool` | `true` | Fold `shell` into `run_code` via `FOLD_INTO_CODE_MODE`; set `false` to keep `shell` native |
| `scoped_models` | `list[str]` | `[]` | Ordered model specs or globs (e.g. `"claude:*"`) cycled via `Ctrl+P` / `Alt+P` |
| `theme` | `str` | `"tokyo-night"` | Active Textual theme name |
| `enabled_plugins` | `list[str]` | `["git"]` | Enabled built-in plugins (`"git"`, `"plan"`) |
| `disabled_plugins` | `list[str]` | `[]` | Plugin names explicitly disabled (applies to built-in, drop-in, and entry-point plugins) |
| `plugins.<name>` | `table` | `{}` | Arbitrary per-plugin configuration exposed as `ctx.config` |
| `mcp_servers.<name>` | `table` | `{}` | MCP server definitions (`url`, `headers`, `allowed_tools`, `tool_prefix`, `defer_loading`, `native`, `local`) |
| `skill_dirs` | `list[str]` | `[]` | Extra skill directories prepended ahead of default search paths |
| `agent_dirs` | `list[str]` | `[]` | Extra YAML agent directories prepended ahead of default search paths |
| `enable_subagents` | `bool` | `true` | Expose discovered YAML agents via deferred `SubAgents` |
| `telemetry_enabled` | `bool` | `false` | Opt-in Logfire / OpenTelemetry instrumentation |
| `logfire_service_name` | `str` | `"py"` | Service name reported to Logfire when telemetry is enabled |
| `claude_cli_path` | `str \| null` | `null` | Optional explicit path to the `claude` CLI binary |
| `google_ai_cli_path` | `str \| null` | `null` | Optional explicit path to the `agy` CLI binary |

## Managing Plugins from the CLI

```bash
py plugins list                  # Show enabled/disabled built-in, global, project & entry-point plugins
py plugins enable plan           # Enable a plugin in .py/config.toml
py plugins disable my_plugin     # Disable any plugin in .py/config.toml
py plugins enable plan --global  # Write to ~/.py/config.toml instead
```

## Context Files (`AGENTS.md` / `CLAUDE.md`)

- Global `~/.py/AGENTS.md` and `~/.py/CLAUDE.md` (when present) are loaded automatically via `RepoContext(extra_sources=...)`.
- Workspace `AGENTS.md` / `CLAUDE.md` and nested directory context files apply on top, with deeper files taking precedence.
