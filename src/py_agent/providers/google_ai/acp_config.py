"""Antigravity ACP subprocess arguments, prompt formatting, and config parsing."""

import contextlib
from collections.abc import Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic_ai.messages import BinaryContent
from pydantic_ai.settings import ModelSettings
lazy import acp
lazy from acp import schema

from py_agent._shims.agent_client_protocol.runtime import spawn_acp_agent_process


class ACPSessionResponse(Protocol):
    """Subset of acp.NewSessionResponse fields accessed by AntigravityACPSession."""

    @property
    def session_id(self) -> str: ...
    @property
    def config_options(self) -> Sequence[object] | None: ...


class ACPConnection(Protocol):
    """Subset of acp.ClientSideConnection methods invoked by AntigravityACPSession."""

    async def initialize(self, **kwargs: object) -> object: ...
    async def new_session(
        self,
        *,
        cwd: str,
        mcp_servers: list[object],
        system_prompt: object,
    ) -> ACPSessionResponse: ...
    async def set_config_option(
        self,
        *,
        config_id: str,
        session_id: str,
        value: str | bool,
    ) -> object: ...
    async def prompt(
        self,
        *,
        session_id: str,
        prompt: list[object],
    ) -> object: ...
    async def cancel(self, *, session_id: str) -> object: ...


def build_acp_mcp_server(
    *,
    server_name: str,
    url: str,
    headers: dict[str, str],
) -> object:
    """Construct the ACP HttpMcpServer config pointing at Py's FastMCP bridge."""
    return schema.HttpMcpServer(
        type="http",
        name=server_name,
        url=url,
        headers=[schema.HttpHeader(name=k, value=v) for k, v in headers.items()],
    )


def build_acp_system_prompt(instructions: str) -> object | None:
    """Construct an override ACP SystemPrompt payload when instructions are non-empty."""
    if len(instructions) == 0:
        return None
    return schema.SystemPrompt(
        mode="override",
        content=[schema.TextContentBlock(type="text", text=instructions)],
    )


def wrap_turn_instructions(effective_instructions: str, prompt_text: str) -> str:
    """Prepend Py's effective instructions to the initial ACP turn prompt."""
    trimmed = effective_instructions.strip()
    if len(trimmed) == 0:
        return prompt_text
    return f"<py_instructions>\n{trimmed}\n</py_instructions>\n\n{prompt_text}"


@dataclass(frozen=True, slots=True)
class ACPSessionLaunch:
    """Parameters required to spawn and configure one Antigravity ACP subprocess."""

    client: object
    binary_path: Path
    disable_telemetry: bool
    env: dict[str, str]
    acp_cwd: str
    server_name: str
    bridge_url: str
    bridge_headers: dict[str, str]
    effective_instructions: str
    model_name: str


async def open_acp_session(
    stack: AsyncExitStack,
    launch: ACPSessionLaunch,
) -> tuple[ACPConnection, str, ACPThinkingOption | None]:
    """Spawn `agy acp`, initialize MCP + system prompt, and select the target model.

    The thinking option is read after the switch, because each model advertises its own levels.
    """
    conn: ACPConnection
    conn, _proc = await stack.enter_async_context(
        spawn_acp_agent_process(
            launch.client,
            launch.binary_path,
            acp_command_args(disable_telemetry=launch.disable_telemetry),
            env=launch.env,
            cwd=launch.acp_cwd,
        )
    )
    await conn.initialize(
        protocol_version=acp.PROTOCOL_VERSION,
        client_capabilities=schema.ClientCapabilities(),
        client_info=schema.Implementation(name="py", version="0.1.0"),
    )
    mcp_server = build_acp_mcp_server(
        server_name=launch.server_name, url=launch.bridge_url, headers=launch.bridge_headers
    )
    session_resp = await conn.new_session(
        cwd=launch.acp_cwd,
        mcp_servers=[mcp_server],
        system_prompt=build_acp_system_prompt(launch.effective_instructions),
    )
    model_cfg_id, _ = extract_model_options(session_resp.config_options)
    default_model_options = session_resp.config_options
    selected_model_options = None
    if model_cfg_id is not None:
        with contextlib.suppress(OSError, RuntimeError, ValueError):
            switched = await conn.set_config_option(
                config_id=model_cfg_id, session_id=session_resp.session_id, value=launch.model_name
            )
            selected_model_options = getattr(switched, "config_options", None)
    thinking_option = extract_thinking_option(
        default_model_options if selected_model_options is None else selected_model_options
    )
    return conn, session_resp.session_id, thinking_option


async def apply_acp_thinking(
    conn: ACPConnection,
    session_id: str,
    option: ACPThinkingOption | None,
    model_settings: ModelSettings | None,
) -> None:
    """Map Py's thinking setting onto the session's advertised thinking option, if any."""
    thinking = None if model_settings is None else model_settings.get("thinking")
    if option is None or thinking is None:
        return
    value = resolve_acp_thinking_value(thinking, option)
    if value is None:
        return
    with contextlib.suppress(OSError, RuntimeError, ValueError):
        await conn.set_config_option(config_id=option.config_id, session_id=session_id, value=value)


_THINKING_OPTION_IDS: frozenset[str] = frozenset(
    {"thinking", "thought_level", "reasoning_effort", "effort"}
)
_EFFORT_ORDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_OFF_ALIASES: frozenset[str] = frozenset({"none", "off", "disabled", "false"})


@dataclass(frozen=True, slots=True)
class ACPThinkingOption:
    """Advertised ACP session config option for thinking or reasoning effort."""

    config_id: str
    is_boolean: bool = False
    allowed_values: tuple[str, ...] = ()


def acp_command_args(*, disable_telemetry: bool = True) -> list[str]:
    """Build standard `agy acp` stdio subprocess arguments."""
    args = ["acp", "--stdio", "--include-default-customizations=false"]
    if disable_telemetry:
        args.append("--disable-telemetry")
    return args


def _iter_select_option_items(opt: object) -> list[object]:
    items: list[object] = []
    for group_or_option in getattr(opt, "options", None) or ():
        nested = getattr(group_or_option, "options", None)
        if nested is None:
            items.append(group_or_option)
        else:
            items.extend(nested)
    return items


def extract_model_options(config_options: Sequence[object] | None) -> tuple[str | None, list[str]]:
    """Inspect ACP NewSessionResponse.config_options for the model selector ID and values."""
    for opt in config_options or ():
        opt_id = getattr(opt, "id", None) or getattr(opt, "config_id", None)
        if opt_id != "model" and getattr(opt, "category", None) != "model":
            continue
        values = [
            val
            for item in _iter_select_option_items(opt)
            if isinstance((val := getattr(item, "value", None)), str) and len(val) > 0
        ]
        return str(opt_id), list(dict.fromkeys(values))
    return None, []


def extract_thinking_option(config_options: Sequence[object] | None) -> ACPThinkingOption | None:
    """Inspect ACP config_options for the thinking/effort option advertised by agy."""
    for opt in config_options or ():
        opt_id = getattr(opt, "id", None) or getattr(opt, "config_id", None)
        if opt_id not in _THINKING_OPTION_IDS:
            continue
        opt_type = str(getattr(opt, "type", "") or "").lower()
        values = tuple(
            dict.fromkeys(
                val
                for item in _iter_select_option_items(opt)
                if isinstance((val := getattr(item, "value", None)), str) and len(val) > 0
            )
        )
        return ACPThinkingOption(
            config_id=str(opt_id),
            is_boolean=(opt_type == "boolean"),
            allowed_values=values,
        )
    return None


def _resolve_off_value(by_lower: dict[str, str], fallback: str) -> str:
    for candidate in ("none", "off", "disabled", "false"):
        if candidate in by_lower:
            return by_lower[candidate]
    for level in _EFFORT_ORDER:
        if level in by_lower:
            return by_lower[level]
    return fallback


def _match_active_effort(
    requested: str,
    by_lower: dict[str, str],
    fallback: str,
) -> str:
    if requested in by_lower:
        return by_lower[requested]
    active_levels = [
        (idx, by_lower[level])
        for idx, level in enumerate(_EFFORT_ORDER)
        if level in by_lower and level not in _OFF_ALIASES
    ]
    if len(active_levels) == 0:
        return fallback
    req_idx = (
        _EFFORT_ORDER.index(requested)
        if requested in _EFFORT_ORDER
        else _EFFORT_ORDER.index("medium")
    )
    for idx, actual in active_levels:
        if idx >= req_idx:
            return actual
    return active_levels[-1][1]


def resolve_acp_thinking_value(
    thinking: object,
    option: ACPThinkingOption,
) -> str | bool | None:
    """Map Pydantic AI unified `thinking` onto an advertised ACP config option value."""
    if option.is_boolean:
        return bool(thinking)
    if len(option.allowed_values) == 0:
        return thinking if isinstance(thinking, (str, bool)) else bool(thinking)
    by_lower = {value.lower(): value for value in option.allowed_values}
    if thinking is False:
        return _resolve_off_value(by_lower, option.allowed_values[0])
    requested = "medium" if thinking is True else str(thinking).strip().lower()
    return _match_active_effort(requested, by_lower, option.allowed_values[0])


def format_acp_instructions(
    instructions: str,
    *,
    server_name: str,
    registered_tools: set[str],
) -> str:
    """Append bridged MCP tool directives to instructions sent to Antigravity ACP."""
    if len(registered_tools) == 0:
        return instructions
    mcp_names = ", ".join(f"mcp_{server_name}_{name}" for name in sorted(registered_tools))
    code_hint = (
        f" Inside `mcp_{server_name}_run_code`, call the async helper functions documented "
        "in its description instead of host filesystem calls."
        if "run_code" in registered_tools
        else ""
    )
    directive = (
        f"\n\nIMPORTANT: Exclusively use Py's bridged MCP tools ({mcp_names}) for ALL file, "
        "search, and shell operations. NEVER call built-in host/IDE tools — they run in an "
        f"empty blocked sandbox.{code_hint}"
    )
    return f"{instructions}{directive}" if len(instructions) > 0 else directive.strip()


def build_acp_prompt_blocks(
    prompt_text: str,
    attachments: Sequence[BinaryContent],
) -> list[object]:
    """Build ACP content blocks from text and optional binary attachments."""
    blocks: list[object] = []
    if len(prompt_text.strip()) > 0:
        blocks.append(schema.TextContentBlock(type="text", text=prompt_text))
    for idx, att in enumerate(attachments):
        if att.media_type.startswith("image/"):
            blocks.append(
                schema.ImageContentBlock(type="image", data=att.base64, mime_type=att.media_type)
            )
        elif att.media_type.startswith("audio/"):
            blocks.append(
                schema.AudioContentBlock(type="audio", data=att.base64, mime_type=att.media_type)
            )
        else:
            blocks.append(
                schema.EmbeddedResourceContentBlock(
                    type="resource",
                    resource=schema.BlobResourceContents(
                        blob=att.base64, mime_type=att.media_type, uri=f"attachment://item-{idx}"
                    ),
                )
            )
    if len(blocks) == 0:
        blocks.append(schema.TextContentBlock(type="text", text="Continue."))
    return blocks
