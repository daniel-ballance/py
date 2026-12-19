# Authoring `PyPlugin` Extensions

A `PyPlugin` is Py's single packaging unit for extending **both** the Pydantic AI agent core and any interactive interface (starting with the Textual TUI), while keeping `core/` and `interfaces/` decoupled across AG-UI 1.0.

## The `PyPlugin` Contract

Import everything from one flat namespace:

```python
from py_agent.plugins import (
    PluginContext,
    PyPlugin,
    SlashCommand,
    ToolRenderer,
    TuiExtension,
)
```

Subclass `PyPlugin`, set `name`, and override only the parts you use:

- `name: str` — unique plugin identifier (required).
- `description: str = ""` — short human description shown in `py plugins list`.
- `skill_dirs: Sequence[Path] = ()` — optional directories containing companion `<skill>/SKILL.md` folders.
- `agent_dirs: Sequence[Path] = ()` — optional directories containing companion YAML specialist agents.
- `agent_capability(self, ctx: PluginContext) -> AbstractCapability[None] | None` — return a standard Pydantic AI `AbstractCapability` (or `CombinedCapability` if bundling multiple capabilities). Return `None` for UI-only plugins.
- `tui_extension(self, ctx: PluginContext) -> TuiExtension | None` — return Textual TUI hooks.
- `interface_extension(self, interface: str, ctx: PluginContext) -> object | None` — general multi-interface hook; by default routes `"tui"` to `self.tui_extension(ctx)`.

### `PluginContext`

- `ctx.settings` — the resolved `PySettings` instance.
- `ctx.workspace` — shortcut for `ctx.settings.resolved_workspace`.
- `ctx.config` — read-only `Mapping[str, object]` populated from `[plugins.<your_name>]` in `~/.py/config.toml` and `.py/config.toml`.

### `TuiExtension`

Accepts normal Python lists (no 1-tuple trailing commas required):

```python
TuiExtension(
    commands=[SlashCommand("notes", "Show workspace notes", handler)],
    status_items=[lambda: "notes:3"],
    prompt_hooks=[lambda prompt: prompt],
    tool_renderers=[ToolRenderer("add_note", lambda name, args: f"note: {args.get('text', '')}")],
)
```

- `commands`: async or sync `(arg: str) -> str | None` handlers mounted as `/<name>` and surfaced in `/` autocomplete and `F1` Command Palette.
- `status_items`: zero-arg `() -> str` callbacks rendered as compact badges in the footer. Return `""` to hide.
- `prompt_hooks`: `(prompt: str) -> str` preprocessors applied before sending user prompts to the runtime.
- `tool_renderers`: custom header formatters for `ToolCallCard` when a matching tool executes.

## Writing Agent Capabilities

Use standard Pydantic AI `AbstractCapability[None]` + `FunctionToolset` — there is no proprietary Py tool DSL.
Prefer `defer_loading=True` with a concise `id` and `description` so the capability adds only one line to turn 1 and loads its tools into `run_code` on demand via `load_capability(id=...)`:

```python
from dataclasses import dataclass
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import FunctionToolset


@dataclass(kw_only=True)
class NotesCapability(AbstractCapability[None]):
    id: str | None = "notes"
    description: str | None = "Read and append workspace scratchpad notes."
    defer_loading: bool = True

    def get_toolset(self) -> FunctionToolset[None]:
        tools: FunctionToolset[None] = FunctionToolset(id="notes")

        @tools.tool_plain
        def add_note(text: str) -> str:
            """Append one note to the workspace scratchpad."""
            return f"Saved: {text}"

        return tools
```

Because Py runs `CodeMode(dynamic_catalog=True)`, tools registered in `FunctionToolset` automatically become async Python functions (`await add_note(text="...")`) inside `run_code` once loaded.

## Drop-In Loading vs. Packaged Entry Points

### 1. Drop-In Files (Instant Iteration)

Drop a `.py` file (or `<pkg>/__init__.py` directory) into:

- `~/.py/plugins/` (available in all workspaces)
- `<workspace>/.py/plugins/` (project-scoped; overrides global plugins with the same `name`)

Private files starting with `_` or `.` are ignored. Py discovers plugins from each module in priority order:

1. A module-level `plugin` instance (`isinstance(plugin, PyPlugin)`).
2. A module-level `create_plugin()` factory returning a `PyPlugin`.
3. Any concrete `PyPlugin` subclass defined in that file with a non-empty `name` (instantiated with no args).

Drop-in plugins are enabled automatically unless their `name` appears in `disabled_plugins`.
Run `/reload` in the TUI (or `self_reload` from the agent) to re-import edited drop-in files live in-process.

### 2. Installable Python Packages

Export your `PyPlugin` class (or factory) via `pyproject.toml`:

```toml
[project.entry-points."py.plugins"]
notes = "my_notes_plugin:NotesPlugin"
```

Install the package in Py's environment (`uv pip install ...`) and Py discovers it automatically unless listed in `disabled_plugins`.

See [../assets/minimal_tui_plugin.py.example](../assets/minimal_tui_plugin.py.example) and [../assets/hybrid_plugin.py.example](../assets/hybrid_plugin.py.example) for complete copy-paste templates.
