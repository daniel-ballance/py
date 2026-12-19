# py-project-info

This Py plugin summarizes the workspace's Python package without running its build backend. Both the terminal command and the agent read the runtime workspace. With `--connect`, install the plugin on the server. The command uses a session panel without an event subscription, so it reads the manifest only when invoked.

## Try it

With Py installed in a virtual environment and `uv` on your path, run these commands from this example directory.

```bash
py install .
py list
py plugins list
py --skills
py --agents
py
```

In the TUI, try `/project-info`. In this directory the result should include `py-project-info`, version `0.1.0` and the Python requirement. The same command in another workspace reads that workspace's manifest.

- Ask the agent for the package version. It can load the `project_info` capability and evaluate `await project_info()` through `run_code`.
- Invoke `/skill:project-brief` to prepare a contributor summary. This uses Py's default `skills` plugin.
- Start `py --agent packaging-reviewer` for a read-only review. The optional `subagents` plugin also makes this profile available for delegation.

To omit the list of extra dependency groups, add this table to your global Py settings or a trusted project's `.py/config.toml` and run `/reload`.

```toml
[plugins.project_info]
show_extras = false
```

## Adapt the example

The [manifest](pyproject.toml) registers `project_info` in the `py.plugins` group. Keep this key in sync with the [plugin class](src/py_project_info/__init__.py) so disabling it prevents import. The class sets `resource_root` to its own directory. The wheel includes the [skill](src/py_project_info/skills/project-brief/SKILL.md) and [agent](src/py_project_info/agents/packaging-reviewer.yaml) in that directory.

Run `uv build` here to produce a source distribution and wheel. After changing the example, run `py update py-project-info --from .` and restart Py. To uninstall it, run `py remove py-project-info`. The package commands target the virtual environment running Py.
