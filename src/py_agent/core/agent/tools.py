"""Observe the Code Mode selector and model request without guessing plugin tool names."""

import threading
from collections import OrderedDict
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal, TypedDict, Unpack
from weakref import WeakSet, ref

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability, WrapRunHandler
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


@dataclass(slots=True, weakref_slot=True)
class _RunToken:
    owner: str | None
    parent: _RunToken | None = None
    invalid: bool = False

    def is_invalid(self) -> bool:
        return self.invalid or (self.parent is not None and self.parent.is_invalid())


type _ReplKey = tuple[Literal["thread"], str] | tuple[Literal["child"], str, str]
type _ActiveFence = tuple[InMemoryCodeModeReplStore, _RunToken | None]

_RUN_FENCE: ContextVar[tuple[_ActiveFence, ...]] = ContextVar("py_repl_run_fence", default=())


def _delegated_owner_thread(child_id: str, conv_id: str) -> str | None:
    records = owner.records if (owner := DelegationTasks.current()) is not None else {}
    task, visited = records.get(child_id), set[str]()
    while task is not None:
        visited.add(task.id)
        if (parent := task.parent_id) is None or parent in visited or parent not in records:
            return task.conversation_id if len(task.conversation_id.strip()) > 0 else ""
        task = records[parent]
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
        self._lock, self.delegation = threading.Lock(), delegation
        self._entries: OrderedDict[_ReplKey, bytes] = OrderedDict()
        self._child_owners: dict[_ReplKey, str] = {}
        self._active_tokens: list[ref[_RunToken]] = []
        self._total_bytes, self._max_total_bytes = 0, max_total_bytes
        self._max_threads, self._max_state_bytes = max_threads, max_state_bytes

    def _active_context(self) -> tuple[_RunToken | None, bool]:
        for store, fence in _RUN_FENCE.get():
            if store is self:
                return fence, fence is None
        return None, False

    def _resolve_key(self, ctx: RunContext[None]) -> tuple[_ReplKey, str | None] | None:
        conv_id = ctx.conversation_id
        if conv_id is None or len(conv_id.strip()) == 0:
            return None
        if self.delegation and (child_id := DelegationTasks.child_id()) is not None:
            if self._active_context()[1]:
                return None
            owner = _delegated_owner_thread(child_id, conv_id)
            return None if owner == "" else (("child", conv_id, child_id), owner)
        return ("thread", conv_id), None

    def capture_fence(self, ctx: RunContext[None]) -> _RunToken | None:
        if (resolved := self._resolve_key(ctx)) is None:
            return None
        key, child_owner = resolved
        owner = key[1] if key[0] == "thread" else child_owner
        parent: _RunToken | None = None
        if (
            key[0] == "child"
            and (active := self._active_context()[0]) is not None
            and (active.owner == owner or owner is None)
        ):
            parent, owner = active, active.owner if owner is None else owner
        token = _RunToken(owner, parent=parent)
        with self._lock:
            self._active_tokens = [item for item in self._active_tokens if item() is not None]
            self._active_tokens.append(ref(token))
        return token

    def _remove_locked(self, key: _ReplKey) -> bool:
        self._child_owners.pop(key, None)
        if (removed := self._entries.pop(key, None)) is None:
            return False
        self._total_bytes -= len(removed)
        return True

    def _evict_locked(self) -> None:
        while len(self._entries) > 0 and (
            len(self._entries) > self._max_threads or self._total_bytes > self._max_total_bytes
        ):
            evicted_key, evicted = self._entries.popitem(last=False)
            self._total_bytes -= len(evicted)
            self._child_owners.pop(evicted_key, None)

    async def load(self, ctx: RunContext[None], *, fence: _RunToken | None = None) -> bytes | None:
        if (resolved := self._resolve_key(ctx)) is None:
            return None
        active_fence = fence if fence is not None else self._active_context()[0]
        key = resolved[0]
        with self._lock:
            if active_fence is not None and active_fence.is_invalid():
                return None
            if (state := self._entries.get(key)) is not None:
                self._entries.move_to_end(key)
            return state

    async def save(
        self, ctx: RunContext[None], state: bytes | None, *, fence: _RunToken | None = None
    ) -> None:
        if (resolved := self._resolve_key(ctx)) is None:
            return
        active_fence = fence if fence is not None else self._active_context()[0]
        key, owner = resolved
        owner = owner or (active_fence.owner if active_fence is not None else None)
        with self._lock:
            if active_fence is not None and active_fence.is_invalid():
                return
            if state is None or len(state) > min(self._max_state_bytes, self._max_total_bytes):
                self._remove_locked(key)
                return
            self._total_bytes += len(state) - len(self._entries.get(key, b""))
            self._entries[key] = state
            self._entries.move_to_end(key)
            if key[0] == "child" and owner is not None:
                self._child_owners[key] = owner
            self._evict_locked()

    def discard(self, thread_id: str) -> bool:
        with self._lock:
            for item in self._active_tokens:
                if (token := item()) is not None and token.owner == thread_id:
                    token.invalid = True
            self._active_tokens = [
                item for item in self._active_tokens if (t := item()) is not None and not t.invalid
            ]
            removed = self._remove_locked(("thread", thread_id))
            for key in [k for k, o in self._child_owners.items() if o == thread_id]:
                removed = self._remove_locked(key) or removed
            return removed

    def clear(self) -> None:
        with self._lock:
            for item in self._active_tokens:
                if (token := item()) is not None:
                    token.invalid = True
            self._active_tokens.clear()
            self._entries.clear()
            self._child_owners.clear()
            self._total_bytes = 0

    def has_state(self, thread_id: str) -> bool:
        with self._lock:
            return ("thread", thread_id) in self._entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


class InteractiveCapability(WrapperCapability[None]):
    """Keep interactive tools callable directly, outside speculative Code Mode."""


def _checked_read(policy: Permissions[None], tool: str) -> bool:
    return any(
        rule.verdict != "allow"
        and rule.command is None
        and (
            not isinstance(rule.tools, (list, tuple))
            or tool in rule.tools
            or "run_code" in rule.tools
        )
        for rule in (*policy.rules, *policy.managed_rules)
    )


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
    fs = settings.filesystem_tools
    read_only = not settings.shell_tools and set(fs) <= set(READ_ONLY_FILESYSTEM_TOOLS)
    if eager and (read_only or any(_restricted(policy) for policy in policies)):
        host.tool_notes.append(
            "Eager execution disabled · requires unrestricted tool access (YOLO)."
        )
        eager = False
    speculative = tuple(
        tool
        for tool in settings.speculative_tools
        if tool in fs
        and tool in READ_ONLY_FILESYSTEM_TOOLS
        and not any(_checked_read(policy, tool) for policy in policies)
    )
    active_store = observer.repl_store if (opt := options.get("repl_store")) is None else opt
    if isinstance(active_store, InMemoryCodeModeReplStore):
        observer.bind_store(active_store)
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
    tools = ToolInventory(declared=["run_code"], nested=list(settings.filesystem_tools))
    target = tools.nested if settings.fold_shell_into_code_mode else tools.declared
    target.extend(settings.shell_tools)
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
    _bound_stores: WeakSet[InMemoryCodeModeReplStore] = field(default_factory=WeakSet)

    def bind_store(self, store: InMemoryCodeModeReplStore) -> None:
        store.delegation = store.delegation or self.delegation
        self._bound_stores.update((self.repl_store, store))
        self.repl_store = store

    async def wrap_run(
        self, ctx: RunContext[None], *, handler: WrapRunHandler
    ) -> AgentRunResult[object]:
        stores = {self.repl_store, *self._bound_stores}
        fences = tuple((s, s.capture_fence(ctx)) for s in stores) + tuple(
            entry for entry in _RUN_FENCE.get() if entry[0] not in stores
        )
        token = _RUN_FENCE.set(fences)
        try:
            return await handler()
        finally:
            _RUN_FENCE.reset(token)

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
        used = {*native, *nested}
        for tool in requested:
            if tool.restricting_settings and tool.unique_id not in used:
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
