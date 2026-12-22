"""SHIM(pydantic-ai-harness): Trim what Code Mode's sandbox catalog shows for host tools.

Code Mode has no public option to shorten the sandbox catalog. Describe only the fields
available to sandboxed code, flatten XML and avoid repeating help for known file and shell
tools. Keep upstream parameter help if the description or schema changes. The stock shell
description also needs to reflect that CompactShellResults omits finished job handles.

Remove when: review-by: 2027-06-01
"""

import hashlib
import json
import re
from dataclasses import dataclass, replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import WrapperCapability
from pydantic_ai.tools import ObjectJsonSchema, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, AgentToolset

from py_agent._shims.pydantic_ai_harness.code_mode_typed_dict_lists import (
    widen_list_typed_dict_params,
)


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


def _strip_parameter_descriptions(schema: ObjectJsonSchema) -> ObjectJsonSchema:
    """Copy only the sections whose descriptions are already in the summary."""
    slim = schema.copy()
    for section in ("properties", "$defs"):
        if section in schema:
            slim[section] = {
                name: {k: v for k, v in child.items() if k != "description"}
                for name, child in schema[section].items()
            }
    return slim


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


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _sha256_schema(schema: ObjectJsonSchema) -> str:
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return _sha256_text(canonical)


@dataclass(frozen=True)
class _BuiltinCatalogSpec:
    description_sha256: str
    schema_sha256: str
    description: str


_HARNESS_SHELL = "7c876aacc0e626101f1a3f989a3052d7f09f09107a1eaa14987d49b94bbac656"
SHELL_DESCRIPTION = (
    "Run a shell command. Foreground waits for timeout seconds (configured default, max 270) "
    "and returns the last ~16 KB of combined stdout/stderr and exit status. "
    "Chain related commands in one call. Use read_file for files. Setting mode to background "
    "returns immediately with no finish notification. Background jobs, commands still running at "
    "timeout and truncated results include the PID, log path (use tail) and status file. "
    "Use kill with the PID to stop a job."
)

_BUILTIN_CATALOGS: dict[str, _BuiltinCatalogSpec] = {
    "read_file": _BuiltinCatalogSpec(
        description_sha256="2a9a24b249840aa5afb633386fffc5957e2956c8604fbd3838793cd898337607",
        schema_sha256="9c47e0108df4fdb4b4d45de7c3223946cf323388b8ed8a50355dc238b7031258",
        description=(
            "Read a relative path from a 1-indexed line offset. The configured read limit is both "
            "default and maximum. Returns a header and numbered text, the image/PDF/video "
            "itself, or size, media type and leading hex for other binaries."
        ),
    ),
    "write_file": _BuiltinCatalogSpec(
        description_sha256="6a3f966ed9e12feced305c9c5b588b5641cc177f31ed67b4bbd236785856a5cc",
        schema_sha256="f739a65993e64df1cfdd66771a8ea3fb99d2a33a3db5f98cbcc8ee85184fdba1",
        description=(
            "Create or overwrite text at a relative path. If supplied, expected_hash must match "
            "any existing file. Returns confirmation with the new hash."
        ),
    ),
    "edit_file": _BuiltinCatalogSpec(
        description_sha256="5e2048956ee52aab3781c81746c013e49f880acc9cca2bf894e82741e22ffe38",
        schema_sha256="03396a657eb1478e4466a3d2656d34b141149eb91fc84014587c25cd71482917",
        description=(
            "Edit a relative path with old_text/new_text or ordered replacements. Each old_text "
            "must match exactly once after prior replacements. Include context lines for "
            "uniqueness. Writes only if all match and any supplied expected_hash matches the "
            "current file. Returns a summary with the new hash."
        ),
    ),
    "list_files": _BuiltinCatalogSpec(
        description_sha256="d17b1251133bce4be23d7123c49997eed34b5c0aafdb177c277723d2e42abc7d",
        schema_sha256="adfc10650b0e2fcc9dea1be3f5eaa1a671d85acce3f85093ed6c45b52eab0bf6",
        description=(
            "List files recursively, sorted one per line, with paths relative to the working "
            "directory. Respects ignore files and skips hidden files. Optional glob like *.py or "
            "src/**."
        ),
    ),
    "grep": _BuiltinCatalogSpec(
        description_sha256="75d6ff1431a0dca8b77c4384a2bc0807e903238b979e3889b62a90607ca5369e",
        schema_sha256="79008f6e6a61cdb2ec1268334666c5d25907c1cc0b420658cad7bb345428ce3a",
        description=(
            "Search a relative file or directory with ripgrep regex (literal=True for exact "
            "text). Respects ignore files and skips hidden files. Filter by glob or ripgrep "
            "file_type (py, rust). Returns line and file counts, file:line:text matches and 0-20 "
            "file-line-text context lines. Long lines show a window around the match."
        ),
    ),
    "shell": _BuiltinCatalogSpec(
        description_sha256=_HARNESS_SHELL,
        schema_sha256="04f6b9b80d02a00774570b495c608445e17ffa1f5abf359c236cc73ee49045e6",
        description=SHELL_DESCRIPTION,
    ),
}


def catalog_description(name: str, description: str | None) -> str | None:
    """Return plain docstring text and Py's own `shell` summary."""
    if name == "shell" and description is not None and _sha256_text(description) == _HARNESS_SHELL:
        return SHELL_DESCRIPTION
    return plain_description(description)


def slim_tool_definition(tool_def: ToolDefinition) -> ToolDefinition:
    """Deduplicate catalog prose and schema docs for verified built-in tools, safely on drift."""
    spec = _BUILTIN_CATALOGS.get(tool_def.name)
    if (
        spec is not None
        and tool_def.description is not None
        and _sha256_text(tool_def.description) == spec.description_sha256
        and _sha256_schema(tool_def.parameters_json_schema) == spec.schema_sha256
    ):
        return replace(
            tool_def,
            description=spec.description,
            parameters_json_schema=_strip_parameter_descriptions(tool_def.parameters_json_schema),
            return_schema=slim_return_schema(tool_def.return_schema),
        )
    return replace(
        tool_def,
        description=catalog_description(tool_def.name, tool_def.description),
        return_schema=slim_return_schema(tool_def.return_schema),
    )


async def _slim_returns(ctx: RunContext[None], defs: list[ToolDefinition]) -> list[ToolDefinition]:
    _ = ctx
    return [widen_list_typed_dict_params(slim_tool_definition(td)) for td in defs]


@dataclass
class SlimReturnSchemas(WrapperCapability[None]):
    """Wrap a capability so the sandbox catalog shows its return types without framework docs."""

    def get_toolset(self) -> AgentToolset[None] | None:
        """Prepare the wrapped toolset, keeping its tools, kinds and lifecycle hooks."""
        inner = self.wrapped.get_toolset()
        return inner.prepared(_slim_returns) if isinstance(inner, AbstractToolset) else inner
