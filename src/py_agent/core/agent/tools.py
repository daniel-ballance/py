"""Observe the Code Mode selector and model request without guessing plugin tool names."""

import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, TypedDict, Unpack

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_harness import CodeMode, Skills
from pydantic_ai_harness.code_mode import CodeModeReplStore
from pydantic_ai_harness.permissions import Permissions
lazy from pydantic_ai_harness.sub_agents import DelegationTasks

from py_agent.config import PySettings
from py_agent.plugins import PluginRegistry
from py_agent.plugins.contracts import AgentServices
from py_agent.plugins.specs import READ_ONLY_FILESYSTEM_TOOLS

MAX_REPL_THREADS = 64
MAX_REPL_STATE_BYTES = 16 * 1024 * 1024
MAX_REPL_TOTAL_BYTES = 64 * 1024 * 1024

type _ThreadKey = tuple[Literal["thread"], str]
type _ChildKey = tuple[Literal["child"], str, str]
type _ReplKey = _ThreadKey | _ChildKey


def _delegated_owner_thread(child_id: str, conv_id: str) -> str | None:
    owner = DelegationTasks.current()
    if owner is None:
        return conv_id if conv_id != child_id else None
    task = owner.records.get(child_id)
    visited: set[str] = set()
    while task is not None:
        visited.add(task.id)
        if (
            task.parent_id is None
            or task.parent_id in visited
            or task.parent_id not in owner.records
        ):
            candidate = task.conversation_id
            return candidate if len(candidate.strip()) > 0 else None
        task = owner.records[task.parent_id]
    return conv_id if conv_id != child_id else None


class InMemoryCodeModeReplStore:
    """Thread-safe, bounded in-memory `CodeModeReplStore` scoped per conversation."""

    def __init__(
        self,
        *,
        max_threads: int = MAX_REPL_THREADS,
        max_state_bytes: int = MAX_REPL_STATE_BYTES,
        max_total_bytes: int = MAX_REPL_TOTAL_BYTES,
        delegation: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[_ReplKey, bytes] = OrderedDict()
        self._child_owners: dict[_ReplKey, str] = {}
        self._total_bytes = 0
        self._max_threads = max_threads
        self._max_state_bytes = max_state_bytes
        self._max_total_bytes = max_total_bytes
        self.delegation = delegation

    def _resolve_key(self, ctx: RunContext[None]) -> tuple[_ReplKey, str | None] | None:
        conv_id = ctx.conversation_id
        if conv_id is None or len(conv_id.strip()) == 0:
            return None
        if self.delegation:
            child_id = DelegationTasks.child_id()
            if child_id is not None:
                return ("child", conv_id, child_id), _delegated_owner_thread(child_id, conv_id)
        return ("thread", conv_id), None

    def _remove_locked(self, key: _ReplKey) -> bool:
        removed = self._entries.pop(key, None)
        self._child_owners.pop(key, None)
        if removed is None:
            return False
        self._total_bytes -= len(removed)
        return True

    def _evict_locked(self) -> None:
        while len(self._entries) > self._max_threads or (
            self._total_bytes > self._max_total_bytes and len(self._entries) > 1
        ):
            evicted_key, evicted = self._entries.popitem(last=False)
            self._total_bytes -= len(evicted)
            self._child_owners.pop(evicted_key, None)

    async def load(self, ctx: RunContext[None]) -> bytes | None:
        """Return the stored REPL snapshot for this conversation, or `None`."""
        resolved = self._resolve_key(ctx)
        if resolved is None:
            return None
        key, _ = resolved
        with self._lock:
            state = self._entries.get(key)
            if state is not None:
                self._entries.move_to_end(key)
            return state

    async def save(self, ctx: RunContext[None], state: bytes | None) -> None:
        """Persist `state` for this conversation, or forget it when `None` or oversized."""
        resolved = self._resolve_key(ctx)
        if resolved is None:
            return
        key, owner_thread = resolved
        with self._lock:
            if state is None or len(state) > self._max_state_bytes:
                self._remove_locked(key)
                return
            previous = self._entries.get(key)
            if previous is not None:
                self._total_bytes -= len(previous)
            self._entries[key] = state
            self._entries.move_to_end(key)
            self._total_bytes += len(state)
            if owner_thread is not None:
                self._child_owners[key] = owner_thread
            self._evict_locked()

    def discard(self, thread_id: str) -> bool:
        """Forget stored REPL state for `thread_id` and any delegated child entries."""
        with self._lock:
            removed = self._remove_locked(("thread", thread_id))
            child_keys = [key for key, owner in self._child_owners.items() if owner == thread_id]
            for child_key in child_keys:
                removed = self._remove_locked(child_key) or removed
            return removed

    def clear(self) -> None:
        """Drop every cached REPL snapshot in this store."""
        with self._lock:
            self._entries.clear()
            self._child_owners.clear()
            self._total_bytes = 0

    def has_state(self, thread_id: str) -> bool:
        """Return whether `thread_id` currently has a stored REPL snapshot."""
        with self._lock:
            return ("thread", thread_id) in self._entries

    def __len__(self) -> int:
        """Return the number of stored REPL snapshots."""
        with self._lock:
            return len(self._entries)


class InteractiveCapability(WrapperCapability[None]):
    """Keep interactive tools callable directly, outside speculative Code Mode."""


def _checked_read(policy: Permissions[None], tool: str) -> bool:
    for rule in (*policy.rules, *policy.managed_rules):
        if rule.verdict == "allow" or rule.command is not None:
            continue
        if (
            not isinstance(rule.tools, (list, tuple))
            or tool in rule.tools
            or "run_code" in rule.tools
        ):
            return True
    return False


def _restricted(policy: Permissions[None]) -> bool:
    return (
        policy.mode != "full"
        or policy.max_mode != "full"
        or bool(policy.protected_paths or policy.protected_commands)
        or any(rule.verdict != "allow" for rule in (*policy.rules, *policy.managed_rules))
    )


class CodeModeOptions(TypedDict, total=False):
    repl_store: CodeModeReplStore[None] | None


def build_code_mode(
    settings: PySettings,
    registry: PluginRegistry,
    observer: ObserveTools,
    policies: Sequence[Permissions[None]],
    host: AgentServices,
    **options: Unpack[CodeModeOptions],
) -> CodeMode[None]:
    """Configure CodeMode speculation, eager guard, and native capability exemptions."""
    eager = any(p.eager_code_mode for p in registry.plugins)
    read_only = not settings.shell_tools and set(settings.filesystem_tools) <= set(
        READ_ONLY_FILESYSTEM_TOOLS
    )
    if eager and (read_only or any(_restricted(policy) for policy in policies)):
        host.tool_notes.append(
            "Eager execution disabled · requires unrestricted tool access (YOLO)."
        )
        eager = False
    speculative = tuple(
        tool
        for tool in settings.speculative_tools
        if tool in settings.filesystem_tools
        and tool in READ_ONLY_FILESYSTEM_TOOLS
        and not any(_checked_read(policy, tool) for policy in policies)
    )
    repl_store = options.get("repl_store")
    if repl_store is None:
        observer.repl_store.delegation = observer.delegation
        active_store: CodeModeReplStore[None] = observer.repl_store
    else:
        active_store = repl_store
    return CodeMode(
        speculate=speculative or None,
        eager=eager,
        tools=observer.select,
        repl_store=active_store,
        native_capabilities=(
            InteractiveCapability,
            *(cls for p in registry.plugins for cls in p.native_capabilities),
        ),
    )


@dataclass
class ToolInventory:
    declared: list[str] = field(default_factory=list)
    nested: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    native: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def initial_inventory(
    capabilities: list[AbstractCapability[None]], settings: PySettings
) -> ToolInventory:
    """Preview the baseline until a concrete model request is available."""
    tools = ToolInventory(
        declared=["run_code"],
        nested=list(settings.filesystem_tools),
    )
    (tools.nested if settings.fold_shell_into_code_mode else tools.declared).extend(
        settings.shell_tools
    )
    if "read_file" not in settings.filesystem_tools:
        tools.nested.extend(("read_tool_result", "grep_tool_result"))
    tools.deferred = [cap.id for cap in capabilities if cap.defer_loading and cap.id is not None]
    if tools.deferred or any(isinstance(cap, Skills) for cap in capabilities):
        tools.declared.append("load_capability")
    return tools


@dataclass
class ObserveTools(AbstractCapability[None]):
    """Use the public Code Mode selector and deferred catalog for each request."""

    delegation: bool = False
    repl_store: InMemoryCodeModeReplStore = field(default_factory=InMemoryCodeModeReplStore)
    initial: ToolInventory = field(default_factory=ToolInventory)
    by_thread: dict[str, ToolInventory] = field(default_factory=dict)
    _pending: dict[str, set[str]] = field(default_factory=dict)

    def select(self, ctx: RunContext[None], tool_def: ToolDefinition) -> bool:
        """Keep approvals and external tools native, like the default CodeMode selector."""
        if tool_def.defer:
            return False
        if ctx.is_tool_available(tool_def):
            self._pending.setdefault(ctx.conversation_id or "", set()).add(tool_def.name)
        return True

    async def prepare_model_request(
        self, ctx: RunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if self.delegation and DelegationTasks.child_id() is not None:
            self._pending.pop(ctx.conversation_id or "", None)
            return request_context
        params = request_context.model_request_parameters
        requested = params.native_tools
        if params.native_tools or params.deferred_capabilities:
            _, params = request_context.model.prepare_request(
                request_context.model_settings, params
            )
        key = ctx.conversation_id or ""
        nested = sorted(self._pending.pop(key, ()))
        native = [t.unique_id for t in params.native_tools]
        notes = list(self.initial.notes)
        for tool in requested:
            if (
                tool.restricting_settings
                and tool.unique_id not in native
                and tool.unique_id not in nested
            ):
                settings = ", ".join(sorted(tool.restricting_settings))
                notes.append(f"{tool.unique_id} unavailable with {settings} on this model.")
        self.by_thread[key] = ToolInventory(
            declared=[t.name for t in params.declared_function_tools],
            nested=nested,
            deferred=[entry.id for entry in params.deferred_capabilities if not entry.active],
            native=native,
            notes=notes,
        )
        return request_context
