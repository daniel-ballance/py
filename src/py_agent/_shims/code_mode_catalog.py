"""SHIM(pydantic-ai-harness): Trim what Code Mode's sandbox catalog shows for host tools.

`CodeMode` renders each folded tool's full return schema into the sandbox catalog, so a reader's
`BinaryContent` carries Pydantic AI's field documentation into every request, and each docstring
keeps the `<summary>`/`<returns>` XML Pydantic AI builds for a documented return value. The
harness has no option to shape the catalog, so the wrapped toolset's return schemas are reduced to
the string fields sandboxed code can use, and the XML becomes a plain `Returns:` line inside the
Python docstring the catalog already is. The harness's `shell` text also says a finished command
returns its PID, log and status paths, which Py's `CompactShellResults` drops; when it is exactly
the text this was written against, it is replaced by a shorter one that matches what Py returns.

Remove when: review-by: 2027-06-01
"""

import hashlib
import re
from dataclasses import dataclass, replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import WrapperCapability
from pydantic_ai.tools import ObjectJsonSchema, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, AgentToolset


def slim_return_schema(schema: ObjectJsonSchema | None) -> ObjectJsonSchema | None:
    """Reduce the `BinaryContent` type a reader returns to the string fields code can use."""
    defs = (schema or {}).get("$defs")
    binary = defs.get("BinaryContent") if isinstance(defs, dict) else None
    if schema is None or not isinstance(defs, dict) or not isinstance(binary, dict):
        return schema
    fields = {name: {"type": "string"} for name in binary.get("required", ())}
    slim = {key: value for key, value in binary.items() if key != "description"}
    slim |= {"properties": fields, "required": list(fields)}
    return {**schema, "$defs": {**defs, "BinaryContent": slim}}


_XML = re.compile(
    r"<summary>(?P<summary>.*?)</summary>\n<returns>\n(?:<type>.*?</type>\n)?"
    r"<description>(?P<returns>.*?)</description>\n</returns>",
    re.DOTALL,
)


def plain_description(description: str | None) -> str | None:
    """Turn Pydantic AI's `<summary>`/`<returns>` docstring XML into plain docstring text."""
    found = _XML.fullmatch(description or "")
    if found is None:
        return description
    return f"{found['summary']}\n\nReturns: {found['returns']}"


_HARNESS_SHELL = "7c876aacc0e626101f1a3f989a3052d7f09f09107a1eaa14987d49b94bbac656"
SHELL_DESCRIPTION = """\
Run a shell command and return its output.

Foreground (the default) waits up to `timeout` seconds (at most 270) and returns the last ~16 KB
of combined stdout/stderr and the exit status; a finished command needs nothing more. Chain
related commands in one call (e.g. `cmd1; cmd2`); read files with `read_file`, not `cat`. A
background job, a command still running at its timeout and truncated output also return the PID,
log path and status file: read the log (e.g. `tail` in a later call) and stop the process with
`kill` and the PID. No notification arrives when a background job finishes."""


def catalog_description(name: str, description: str | None) -> str | None:
    """Return plain docstring text and Py's own `shell` summary."""
    if name == "shell" and description is not None:
        digest = hashlib.sha256(description.encode()).hexdigest()
        if digest == _HARNESS_SHELL:
            return SHELL_DESCRIPTION
    return plain_description(description)


async def _slim_returns(ctx: RunContext[None], defs: list[ToolDefinition]) -> list[ToolDefinition]:
    _ = ctx
    return [
        replace(
            td,
            description=catalog_description(td.name, td.description),
            return_schema=slim_return_schema(td.return_schema),
        )
        for td in defs
    ]


@dataclass
class SlimReturnSchemas(WrapperCapability[None]):
    """Wrap a capability so the sandbox catalog shows its return types without framework docs."""

    def get_toolset(self) -> AgentToolset[None] | None:
        """Prepare the wrapped toolset, keeping its tools, kinds and lifecycle hooks."""
        inner = self.wrapped.get_toolset()
        return inner.prepared(_slim_returns) if isinstance(inner, AbstractToolset) else inner
