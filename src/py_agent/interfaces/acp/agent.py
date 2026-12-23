"""ACP v2 handlers. Session IDs are the runtime's persisted conversation IDs."""

import asyncio
from collections.abc import Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Protocol

from acp import RequestError
from acp.experimental import v2
from acp.experimental.v2 import schema as acp

from py_agent.config import McpServerConfig
from py_agent.interfaces.acp.config import Controls, commands
from py_agent.interfaces.acp.content import Block, mcp_configs
from py_agent.interfaces.acp.events import Projection
from py_agent.interfaces.acp.interaction import Peer
from py_agent.interfaces.acp.session import BUSY, Session
from py_agent.protocol import AgentRuntime, CachedModels, ConcurrentRunError, SessionSummary


class Host(Protocol):
    @property
    def provider(self) -> str | None:
        """Subscription provider whose models this agent offers, or None for all."""
        ...

    def runtime(self, cwd: Path, servers: dict[str, McpServerConfig]) -> AgentRuntime: ...

    async def list_sessions(self, cwd: Path) -> list[SessionSummary]: ...


def _missing(thread: str) -> RequestError:
    return RequestError(-32002, "Resource not found", {"sessionId": thread})


class Sessions:
    def __init__(self, host: Host, workspace: Path | None = None) -> None:
        self.host = host
        self.workspace = workspace.expanduser().resolve() if workspace is not None else None
        self.active: dict[str, Session] = {}
        self.roots: dict[str, Path] = {}
        self.lock = asyncio.Lock()

    def root(self, cwd: str | None) -> Path:
        path = Path(cwd) if cwd is not None else self.workspace or Path.cwd()
        if not path.is_absolute() or not path.is_dir():
            raise RequestError(-32602, "cwd must be an absolute path to a directory.")
        root = path.resolve()
        if self.workspace is not None and root != self.workspace:
            raise RequestError(-32602, "cwd must match --workspace.")
        return root

    def get(self, thread: str) -> Session:
        if thread not in self.active:
            raise _missing(thread)
        return self.active[thread]

    async def open(
        self,
        client: Peer,
        request: acp.NewSessionRequest | acp.ResumeSessionRequest | acp.ForkSessionRequest,
        *,
        forms: bool,
    ) -> Session:
        if bool(request.additional_directories):
            raise RequestError(-32602, "Py uses a single workspace root.")
        if request.system_prompt is not None:
            raise RequestError(-32602, "Py does not accept a client system prompt.")
        if isinstance(request, acp.ForkSessionRequest) and request.cursor_id is not None:
            raise RequestError(-32602, "Unknown fork cursor.")
        root = self.root(request.cwd)
        servers = mcp_configs(request.mcp_servers)
        async with self.lock, AsyncExitStack() as stack:
            runtime = await self.host.runtime(root, servers).__aenter__()
            stack.push_async_callback(runtime.__aexit__, None, None, None)
            thread = await self._resolve(runtime, root, request)
            if thread in self.active:
                raise RequestError(-32600, "Session already open.")
            catalog = runtime.catalog
            cached = catalog.cached_models() if isinstance(catalog, CachedModels) else None
            controls = (
                Controls.from_rows(runtime.session_info(thread), cached, self.host.provider)
                if cached is not None
                else await Controls.discover(runtime, thread, self.host.provider)
            )
            session = Session(
                runtime,
                controls,
                client,
                forms,
                await commands(runtime),
            )
            if isinstance(request, acp.ResumeSessionRequest):
                await self._synchronize(session, root, request)
            await session.send(acp.AvailableCommandsUpdate(available_commands=session.commands))
            self.active[thread] = session
            self.roots[thread] = root
            if cached is not None:
                session.refresh_models(self.host.provider)
            stack.pop_all()
            return session

    async def _synchronize(
        self, session: Session, root: Path, request: acp.ResumeSessionRequest
    ) -> None:
        """Send any requested history, then report the current state."""
        if request.replay_from is not None:
            if not isinstance(request.replay_from, acp.ReplayFromStartVariant):
                raise RequestError(-32602, "Unsupported replay cursor.")
            snapshot = await session.runtime.load_messages_snapshot(session.thread)
            for update in Projection(root).replay(snapshot):
                await session.send(update)
        await session.send(acp.IdleSessionStateUpdate())

    async def _resolve(
        self,
        runtime: AgentRuntime,
        root: Path,
        request: acp.NewSessionRequest | acp.ResumeSessionRequest | acp.ForkSessionRequest,
    ) -> str:
        if isinstance(request, acp.NewSessionRequest):
            return await runtime.new_session()
        thread = request.session_id
        if self.roots.get(thread, root) != root:
            raise _missing(thread)
        if thread not in self.roots and not any(
            row.thread_id == thread for row in await runtime.list_sessions()
        ):
            raise _missing(thread)
        if isinstance(request, acp.ForkSessionRequest):
            try:
                return (await runtime.fork_session(thread)).thread_id
            except LookupError as exc:
                raise RequestError(-32602, str(exc)) from exc
        return thread

    async def listing(self, cwd: str | None) -> acp.ListSessionsResponse:
        root = self.root(cwd)
        rows = await self.host.list_sessions(root)
        sessions = []
        for row in rows:
            self.roots[row.thread_id] = root
            sessions.append(
                acp.SessionInfo(
                    session_id=row.thread_id,
                    cwd=str(root),
                    title=row.label,
                    updated_at=row.last_started_at,
                )
            )
        return acp.ListSessionsResponse(sessions=sessions)

    async def close(self, thread: str) -> None:
        async with self.lock:
            session = self.get(thread)
            del self.active[thread]
            await session.close()

    async def delete(self, thread: str) -> None:
        """Remove a session from Py's catalog, including an empty T3 probe session."""
        async with self.lock:
            if thread in self.active:
                session = self.get(thread)
                session.require_idle()
                try:
                    await session.runtime.catalog.delete_session(thread)
                except ConcurrentRunError as exc:
                    raise RequestError(-32600, BUSY) from exc
                del self.active[thread]
                await session.close()
            else:
                root = self.roots.get(thread) or self.root(None)
                async with self.host.runtime(root, {}) as runtime:
                    try:
                        await runtime.catalog.delete_session(thread)
                    except ConcurrentRunError as exc:
                        raise RequestError(-32600, BUSY) from exc
            self.roots.pop(thread, None)

    async def shutdown(self) -> None:
        async with asyncio.TaskGroup() as tasks:
            for session in self.active.values():
                tasks.create_task(session.close())
        self.active.clear()


class AcpAgent:
    def __init__(self, client: Peer, sessions: Sessions, version: str) -> None:
        self.client = client
        self.sessions = sessions
        self.version = version
        self.forms = False

    async def initialize(
        self, capabilities: acp.ClientCapabilities | None = None, **_metadata: object
    ) -> acp.InitializeResponse:
        self.forms = (
            capabilities is not None
            and capabilities.elicitation is not None
            and capabilities.elicitation.form is not None
        )
        return acp.InitializeResponse(
            protocol_version=v2.PROTOCOL_VERSION,
            info=acp.Implementation(name="py", title="Py", version=self.version),
            capabilities=acp.AgentCapabilities(
                session=acp.SessionCapabilities(
                    prompt=acp.PromptCapabilities(
                        image=acp.PromptImageCapabilities(),
                        embedded_context=acp.PromptEmbeddedContextCapabilities(),
                    ),
                    mcp=acp.McpCapabilities(
                        stdio=acp.McpStdioCapabilities(), http=acp.McpHttpCapabilities()
                    ),
                    fork=acp.SessionForkCapabilities(),
                    delete=acp.SessionDeleteCapabilities(),
                )
            ),
        )

    async def new_session(self, **params: object) -> acp.NewSessionResponse:
        session = await self.sessions.open(
            self.client, acp.NewSessionRequest.model_validate(params), forms=self.forms
        )
        return acp.NewSessionResponse(
            session_id=session.thread,
            config_options=session.controls.options(),
            available_commands=session.commands,
        )

    async def resume_session(self, **params: object) -> acp.ResumeSessionResponse:
        session = await self.sessions.open(
            self.client, acp.ResumeSessionRequest.model_validate(params), forms=self.forms
        )
        return acp.ResumeSessionResponse(
            config_options=session.controls.options(), available_commands=session.commands
        )

    async def fork_session(self, **params: object) -> acp.ForkSessionResponse:
        session = await self.sessions.open(
            self.client, acp.ForkSessionRequest.model_validate(params), forms=self.forms
        )
        return acp.ForkSessionResponse(
            session_id=session.thread,
            config_options=session.controls.options(),
            available_commands=session.commands,
        )

    async def list_sessions(
        self, cwd: str | None = None, cursor: str | None = None, **_metadata: object
    ) -> acp.ListSessionsResponse:
        if cursor is not None:
            raise RequestError(-32602, "Unknown session cursor.")
        return await self.sessions.listing(cwd)

    async def close_session(self, session_id: str, **_metadata: object) -> acp.CloseSessionResponse:
        """Succeed for an inactive session too: v2 treats it as already closed."""
        if session_id in self.sessions.active:
            await self.sessions.close(session_id)
        return acp.CloseSessionResponse()

    async def delete_session(
        self, session_id: str, **_metadata: object
    ) -> acp.DeleteSessionResponse:
        await self.sessions.delete(session_id)
        return acp.DeleteSessionResponse()

    async def set_config_option(
        self,
        session_id: str,
        config_id: str,
        value: object,
        **_metadata: object,
    ) -> acp.SetSessionConfigOptionResponse:
        session = self.sessions.get(session_id)
        session.require_idle()
        session.controls.set_value(config_id, value)
        return acp.SetSessionConfigOptionResponse(config_options=session.controls.options())

    async def prompt(
        self,
        session_id: str,
        prompt: Sequence[Block],
        idempotency_key: str | None = None,
        **_metadata: object,
    ) -> acp.PromptResponse:
        session = self.sessions.get(session_id)
        return acp.PromptResponse(message_id=await session.submit(prompt, idempotency_key))

    async def cancel_session(self, session_id: str, **_metadata: object) -> None:
        if session := self.sessions.active.get(session_id):
            session.cancel()
