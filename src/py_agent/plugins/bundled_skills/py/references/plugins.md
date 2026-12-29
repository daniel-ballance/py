# Authoring `PyPlugin` Extensions

A `PyPlugin` is Py's single packaging unit for extending **both** the Pydantic AI agent core and any interactive interface (starting with the Textual TUI), while keeping `core/` and `interfaces/` decoupled across AG-UI 1.0.

## The `PyPlugin` Contract

Import everything from one flat namespace:

```python
from py_agent.plugins import (
    PluginContext,
    PyPlugin,
    ProviderExtension,
    SlashCommand,
    ToolRenderer,
    TuiExtension,
)
```

Subclass `PyPlugin`, set `name`, and override only the parts you use:

- `name: str` — unique plugin identifier (required).
- `description: str = ""` — short human description shown in `py plugins list`.
- `resource_root: Path | None` — the package directory containing optional `skills/<name>/SKILL.md` and `agents/*.yaml` resources. For installed packages, set `resource_root = Path(__file__).parent` in the package root.
- `skill_dirs` and `agent_dirs` — optional additional paths for nonstandard layouts. Py checks these before that plugin's conventional folders and deduplicates resolved paths.
- `agent_capability(self, ctx: PluginContext) -> AbstractCapability[None] | None` — return a standard Pydantic AI `AbstractCapability` (or `CombinedCapability` if bundling multiple capabilities). Return `None` for UI-only plugins.
- `tui_extension(self, ctx: PluginContext) -> TuiExtension | None` — return Textual TUI hooks.
- `interface_extension(self, interface: str, ctx: PluginContext) -> object | None` — general multi-interface hook; by default routes `"tui"` to `self.tui_extension(ctx)`.

### Providers, tools and session panels

- `agent_capabilities(ctx)` can return several capabilities. The default implementation calls `agent_capability(ctx)`. Use the `native_capabilities` property for a tuple of capability classes whose tools stay outside Code Mode.
- Request hooks (`process_history`, `before_model_request`, `prepare_model_request` and `wrap_model_request`) also run when Py compacts a conversation or calls a YAML specialist, so redaction applies to everything a model receives. There they run without the capability's tools, instructions and run hooks, and messages they queue are dropped, so don't rely on state from `before_run` or `wrap_run`. Return messages you didn't change as they are, because compaction can't shorten a history whose messages were all rebuilt. Set `turn_only_hooks = True` on a plugin whose hooks only add to a turn, such as listing skills.
- `provider(ctx)` returns a `ProviderExtension` scoped to this configuration. Its resolver receives the model ID and optional profile from `prefix@profile:model`. It returns a Pydantic AI model or model spec. Optional callbacks include synchronous `status()`, asynchronous `login(profile)` and asynchronous `models(force_refresh)` returning protocol `ModelCatalogEntry` values. Each model spec must belong to the extension prefix.
- Models that own a stateful session can implement the optional `IndependentSessions` protocol from `py_agent.plugins`. The model's `independent_session()` returns an async context manager that yields a separate model with the same account and settings and closes its resources on exit. Delegated children and background compaction use this hook for concurrent requests. Models without the hook share the serving instance.
- Declare `panel = PanelSpec(command="tasks", description="Show tasks", events="tasks.")` and implement `async session_panel(ctx, thread_id, argument)` returning a `PanelView`. Import both models from `py_agent.protocol`. Use the supplied thread ID for all reads and changes. Omit `events` for a command that runs only when invoked. With an event prefix, the TUI also requests the view at startup, on session changes, on reload and on matching capability events. It renders `text` as plain text, `badge` in the footer, and `notice` as the command reply. The same hook serves HTTP clients.
- Use `ctx.workspace` in a panel for files owned by the runtime. A `tui_extension` runs on the client. With `--connect`, those workspaces can differ.
- A single command receives its arguments verbatim. Adding `extra_commands={"diff": "Show changes"}` to a panel with `command="status"` passes the verb for every command, such as `"status"` or `"diff staged"`. An automatic refresh passes an empty string. Keep that path cheap and free of side effects.
- Set `events="py.workspace"` to refresh after a turn. An in-process TUI also refreshes these panels after a local shell command. Return `PanelView(refresh=True)` only while a panel needs polling. Set `PanelSpec.live_commands=True` only for commands that can safely run during a turn.
- On explicit commands, `detail` opens a scrollable text view. Use `detail_format="diff"` for an inline card with a title and stats in `notice` and a unified patch in `detail`. Set `expanded=True` to open the card immediately. The TUI keeps this snapshot out of model history.
- Set `PanelView.row_styles` to one role per line to style rows and truncate them to the terminal width. Roles are `heading`, `active`, `normal`, `done`, `cancelled` and `muted`. Leave the list empty for a plain panel.
- Slash commands must be unique and may not shadow a built-in. The TUI refreshes command handlers, tool renderers, prompt hooks and badges together on `/reload`.

### In-process MCP servers

Expose a zero-argument factory through `PyPlugin.mcp_servers`. Enable the `mcp` built-in and add a matching `[mcp_servers.workbench]` table with a description. Py constructs the server on first use and again after a refresh. Each factory name must be unique.

```python
from py_agent.plugins import PyPlugin


def workbench():
    from fastmcp import FastMCP

    server = FastMCP("Workbench")

    @server.tool
    def double(value: int) -> int:
        return value * 2

    return server


class WorkbenchPlugin(PyPlugin):
    name = "workbench"
    mcp_servers = {"workbench": workbench}
```

An agent can now use `await mcp_call(server="workbench", tool="double", arguments={"value": 2})` inside Code Mode. See [MCP configuration](configuration.md#mcp-servers) for discovery and filtering.

### Asking the user

Implement `interactive_capability(self, ctx, ask)` for tools that need an interactive client. The hook receives a `PluginContext` and a Harness `Answerer` scoped to the current turn. Py calls this hook only for interactive parent turns and keeps the returned capability outside Code Mode. The `ask_user` builtin returns `AskUser(answerer=ask)`. Enable it to reuse Harness's question tool. Register only one copy of that tool.

The TUI opts in when the runtime catalog implements `SessionQuestions`. An HTTP client can opt in with `forwardedProps.interactive = true` on an AG-UI request or `interactive = true` on a Py `RunRequest`. Keep reading the event stream. A `py.question` custom event carries the Harness request ID and questions in its `value`. POST to `/sessions/{thread_id}/answers` with that ID and one entry per question header. Send selected labels as a list, or a custom answer as a string of up to 4,096 characters.

```json
{"id": "request-id", "answers": {"Format": ["CSV"], "Title": "Monthly report"}}
```

Send `"answers": null` to decline the whole request. A malformed response returns HTTP 400 and leaves the question open. Stale and cross-session responses return HTTP 404. Treat question text as model output and show it literally. Answers enter conversation history.

### Tool approvals

The optional `permissions` built-in checks calls inside Code Mode. Another plugin cannot replace an active `permissions` plugin. For a tool that must ask regardless of mode, use Pydantic AI's approval mechanism. Keep side effects inside execution so validation and discovery can run before approval.

Py detects the `InteractiveApprovals` capability during agent composition. It enables the approval channel for interactive turns independently of plugin names. The `permissions` built-in supplies this handler and Harness's `DenyUnanswered` fallback. A plugin implementing its own handler can import `InteractiveApprovals` and `current_approver` from `py_agent.plugins.approvals`. Use `current_approver.get()` only during a live turn and handle the absence of an approver explicitly.

An interactive client implements `SessionApprovals` independently of `SessionQuestions`. Display the `py.approval` event's `agent`, optional `child_id`, `tool`, `arguments` and `reason` as literal text. After a human decision, POST to `/sessions/{thread_id}/approvals` with the event's request ID. Each ID is valid once in the active conversation.

```json
{"id": "request-id", "decision": "deny", "feedback": "Please run the tests first."}
```

Decisions are `allow` for one call, `deny` with optional feedback, or `remember` when `remember_subject` is present. Remembering covers the same tool and subject within that conversation until reload or shutdown. Decline on Escape and keep consuming the stream while waiting. Stale replies return HTTP 404. Invalid decisions return HTTP 400 and leave the request open.

### Session state and transcript changes

Return a `SessionExtension` from `session_extension(ctx)` when the plugin needs to restore conversation state. Import `SessionExtension` and `PanelChangeEvent` from `py_agent.plugins.session`. One extension serves multiple conversations, so key any state by thread. The runtime passes the same instance as `ctx.session` in panel calls. It participates in the agent's capability hooks and can implement the following async callbacks.

- `close()` drains plugin-owned work on shutdown and reload, before releasing model resources.
- `delete_session(thread_id)` releases state for a deleted conversation.
- `fork_session(source, target, messages, *, current)` initializes the child before its first checkpoint. For historical forks use the selected messages. Only a current fork can use the parent's live state.
- `after_compaction(thread, messages, kept_from)` runs while preparing a compacted candidate (including manual candidates that may be discarded if they do not save context), so hooks must stay free of persistent side effects. Insert any missing context before the unchanged tail and return its new start index. Keep the user's request last.

To annotate a tool result, create a `PanelChange(summary=..., detail=..., compact=True)` from `py_agent.protocol` and call `await ctx.emit(PanelChangeEvent.record(part, change))` on its outer `ToolReturnPart` before step persistence. This records the same detail for live display and replay. Keep the default `compact=False` when other actions or output also need to remain visible.

### `PluginContext`

- `ctx.settings` — the resolved `PySettings` instance.
- `ctx.workspace` — shortcut for `ctx.settings.resolved_workspace`.
- During capability registration, use `ctx.agent.resolve(spec)` to route model IDs and `ctx.agent.reasoning_levels(spec)` to check effort support when provided. `ctx.agent.tool_notes` accepts notices for `/session`. Register `ctx.agent.tool_summaries[name]` to label a nested Code Mode tool in both live and resumed transcripts. Return a short plain-text label suitable for storage and display to HTTP clients.
- `ctx.config` — read-only `Mapping[str, object]` populated from `[plugins.<your_name>]` in `~/.py/config.toml` and `.py/config.toml`.

### `TuiExtension`

Accepts normal Python lists (no 1-tuple trailing commas required):

```python
TuiExtension(
    commands=[SlashCommand("hello", "Show a local greeting", handler)],
    status_items=[lambda: "hello"],
    prompt_hooks=[lambda prompt: prompt],
    tool_renderers=[ToolRenderer("add_note", lambda name, args: f"note: {args.get('text', '')}")],
)
```

- `commands`: async or sync `(arg: str) -> str | None` handlers mounted as `/<name>` and surfaced in `/` autocomplete and `F1` Command Palette.
- `status_items`: zero-arg `() -> str` callbacks rendered as compact badges in the footer. Return `""` to hide.
- `prompt_hooks`: `(prompt: str) -> str` preprocessors applied before sending user prompts to the runtime.
- `tool_renderers`: custom header formatters for `ToolCallCard` when a matching tool executes. Use `ToolRenderer(name, render_header, compact=True)` to collapse successful calls to a single expandable line. Errors remain visible.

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

Because Py runs `CodeMode(dynamic_catalog=True)`, tools registered in `FunctionToolset` automatically become async Python functions (`await add_note(text="...")`) inside `run_code` once loaded. Live clients receive the input and output of each public nested call. A tool with `ui_visibility="private"` or `"redacted"` also makes `run_code` non-public, and Py then sends no nested input or output for that script.

## Drop-In Loading vs. Packaged Entry Points

### 1. Drop-In Files (Instant Iteration)

Drop a `.py` file (or `<pkg>/__init__.py` directory) into:

- `~/.py/plugins/` (available in all workspaces)
- `<workspace>/.py/plugins/` (project-scoped; overrides global plugins with the same `name`)

Private files starting with `_` or `.` are ignored. Py discovers plugins from each module in priority order:

1. A module-level `plugin` instance (`isinstance(plugin, PyPlugin)`).
2. A module-level `create_plugin()` factory returning a `PyPlugin`.
3. Any concrete `PyPlugin` subclass defined in that file with a non-empty `name` (instantiated with no args).

A drop-in package can put `skills/` and `agents/` next to its `__init__.py`. Installed packages may set `resource_root` to the directory containing those folders. The explicit directory hooks still support nonstandard layouts.

Discovery runs trusted Python code. Py skips project drop-ins until the operator grants [project trust](configuration.md#project-trust). `--no-plugins` and `enabled_plugins = []` skip it entirely. Py skips disabled filenames, package names and entry-point names before importing. If the exported plugin name differs from the source name, disabling only the exported name still lets that module execute during discovery.

Use `py plugins list` to diagnose import errors, missing dependencies and name conflicts. Later registrations replace earlier plugins of the same name. Py loads built-ins first, then installed entry points, global drop-ins and trusted project drop-ins. Each overridden row identifies its replacement. The listing continues after a failed import and exits with status 1. A normal launch stops on discovery errors. Use `--no-plugins` for a clean launch while fixing a broken plugin.

Run `/plugins` to inspect the current inventory and `/reload` to refresh it. A changed row indicates different display metadata, origin or drop-in entry file contents. Edits confined to helper files or settings can reload without changing this inventory. Import failures and duplicate slash commands leave the previous local registry in place. A connected client reloads after the server, so a client error can follow a successful server reload.

### 2. Installable Python Packages

Export your `PyPlugin` class (or factory) via `pyproject.toml`:

```toml
[project.entry-points."py.plugins"]
notes = "my_notes_plugin:NotesPlugin"
```

Keep the entry-point key and `PyPlugin.name` identical so Py can skip a disabled plugin before importing it. The Python distribution can have a different name. In the repository's `examples/py-project-info`, the distribution is `py-project-info`, the import package is `py_project_info` and the plugin is `project_info`. The example uses `uv_build` to ship the Python module, skill and agent together.

Use `py install SOURCE` with a trusted local path, wheel or Python requirement. Py runs `uv pip` in its own virtual environment and discovers installed `py.plugins` entry points automatically. `py list` reads metadata even if an import would fail. Verify activation with `py plugins list`, `py --skills` and `py --agents`.

Use `py update DISTRIBUTION` for index packages. For a local directory or wheel, use `py update DISTRIBUTION --from PATH` to reinstall from that source. For another direct URL, use `py install SOURCE` again. Restart Py to pick up updated Python modules. `py remove DISTRIBUTION` removes all of that distribution's entry points and bundled resources. Configuration is preserved.

See [../assets/minimal_tui_plugin.py.example](../assets/minimal_tui_plugin.py.example) and [../assets/hybrid_plugin.py.example](../assets/hybrid_plugin.py.example) for complete copy-paste templates.
