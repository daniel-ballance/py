"""ACP v1 uses blocking prompts, separate tool starts, and chunk-only messages."""

from collections.abc import Iterator, Sequence

from acp import RequestError
from acp import schema as v1
from acp.agent import AgentSideConnection
from acp.experimental.v2 import schema as v2
from acp.experimental.v2.interfaces import CreateElicitationResponse
from pydantic import BaseModel, TypeAdapter

from py_agent.interfaces.acp.agent import Sessions
from py_agent.interfaces.acp.config import Controls
from py_agent.interfaces.acp.events import Update
from py_agent.interfaces.acp.session import Session

type Server = v1.HttpMcpServer | v1.SseMcpServer | v1.AcpMcpServer | v1.McpServerStdio
type Block = (
    v1.TextContentBlock
    | v1.ImageContentBlock
    | v1.AudioContentBlock
    | v1.ResourceContentBlock
    | v1.EmbeddedResourceContentBlock
)


def _wire(item: BaseModel) -> dict[str, object]:
    data = item.model_dump(mode="json", by_alias=True, exclude_none=True)
    if isinstance(item, v2.ConfigOptionUpdate):
        for option in data["configOptions"]:
            option["id"] = option.pop("configId")
    return data


def _options(
    controls: Controls,
) -> list[v1.SessionConfigOptionSelect | v1.SessionConfigOptionBoolean]:
    result = []
    for option in controls.options():
        data = _wire(option)
        data["id"] = data.pop("configId")
        model = (
            v1.SessionConfigOptionSelect
            if option.type == "select"
            else v1.SessionConfigOptionBoolean
        )
        result.append(model.model_validate(data))
    return result


class LegacyClient:
    def __init__(self, connection: AgentSideConnection) -> None:
        self.connection = connection
        self.calls: set[tuple[str, str]] = set()
        self.errors: dict[str, str] = {}
        self.live: set[str] = set()
        self.compaction = False

    def _updates(self, thread: str, update: Update) -> Iterator[dict[str, object]]:
        if isinstance(
            update,
            (
                v2.RunningSessionStateUpdate,
                v2.RequiresActionSessionStateUpdate,
                v2.IdleSessionStateUpdate,
            ),
        ):
            return
        if isinstance(update, v2.SessionNotice):
            self.errors[thread] = update.title
            return
        if isinstance(update, v2.SessionCompactionUpdate) and not self.compaction:
            return
        if isinstance(update, (v2.UserMessageUpdate, v2.AgentMessageUpdate, v2.AgentThoughtUpdate)):
            if thread not in self.live:
                for block in update.content or ():
                    yield {
                        "sessionUpdate": f"{update.session_update}_chunk",
                        "messageId": update.message_id,
                        "content": _wire(block),
                    }
            return
        if isinstance(update, v2.SessionPlanUpdate) and isinstance(update.plan, v2.PlanUpdateItems):
            yield {
                "sessionUpdate": "plan",
                "entries": [_wire(e) for e in update.plan.entries if e.status != "cancelled"],
            }
            return
        if isinstance(update, v2.SessionPlanRemovedUpdate):
            yield {"sessionUpdate": "plan", "entries": []}
            return
        if isinstance(update, v2.SessionToolCallUpdate):
            yield self._tool(thread, update)
        else:
            yield _wire(update)

    def _tool(self, thread: str, update: v2.SessionToolCallUpdate) -> dict[str, object]:
        data = _wire(update)
        key = (thread, update.tool_call_id)
        if key not in self.calls:
            data["sessionUpdate"] = "tool_call"
            data.setdefault("title", "Tool")
            self.calls.add(key)
        if update.status == "cancelled":
            data["status"] = "failed"
        if update.status in ("cancelled", "failed", "completed"):
            self.calls.discard(key)
        return data

    async def session_update(self, session_id: str, update: Update) -> None:
        for data in self._updates(session_id, update):
            item = v1.SessionNotification.model_validate({"sessionId": session_id, "update": data})
            await self.connection.session_update(session_id, item.update)

    async def request_permission(
        self,
        session_id: str,
        title: str,
        options: list[v2.PermissionOption],
        description: str,
        subject: v2.ToolCallPermissionSubjectVariant,
    ) -> v2.RequestPermissionResponse:
        call = v1.ToolCallUpdate.model_validate(
            {**_wire(subject.tool_call), "title": f"{title} · {description}"}
        )
        result = await self.connection.request_permission(
            session_id, call, [v1.PermissionOption.model_validate(_wire(o)) for o in options]
        )
        return v2.RequestPermissionResponse.model_validate(_wire(result))

    async def create_elicitation(
        self,
        message: str,
        mode: str,
        *,
        session_id: str,
        requested_schema: v2.ElicitationSchema,
    ) -> CreateElicitationResponse:
        if mode != "form":
            raise RequestError.method_not_found(mode)
        form = v1.ElicitationFormSessionMode(
            session_id=session_id,
            requested_schema=v1.ElicitationSchema.model_validate(_wire(requested_schema)),
        )
        result = await self.connection.create_elicitation(message, form)
        return TypeAdapter(CreateElicitationResponse).validate_python(_wire(result))


class LegacyAgent:
    def __init__(self, connection: AgentSideConnection, sessions: Sessions, version: str) -> None:
        self.client = LegacyClient(connection)
        self.sessions = sessions
        self.version = version
        self.forms = False

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: v1.ClientCapabilities | None = None,
        client_info: v1.Implementation | None = None,
        **_meta: object,
    ) -> v1.InitializeResponse:
        _ = client_info
        if client_capabilities is not None:
            forms = client_capabilities.elicitation
            self.forms = forms is not None and forms.form is not None
            session = client_capabilities.session
            self.client.compaction = session is not None and session.compaction is not None
        return v1.InitializeResponse(
            protocol_version=protocol_version,
            agent_info=v1.Implementation(name="py", title="Py", version=self.version),
            auth_methods=[],
            agent_capabilities=v1.AgentCapabilities(
                load_session=True,
                prompt_capabilities=v1.PromptCapabilities(image=True, embedded_context=True),
                mcp_capabilities=v1.McpCapabilities(http=True),
                session_capabilities=v1.SessionCapabilities(
                    list=v1.SessionListCapabilities(),
                    resume=v1.SessionResumeCapabilities(),
                    close=v1.SessionCloseCapabilities(),
                ),
            ),
        )

    async def _open(
        self,
        cwd: str,
        thread: str | None,
        servers: Sequence[Server] | None,
        directories: list[str] | None,
        *,
        replay: bool = False,
    ) -> Session:
        configs = [
            _wire(s) if not isinstance(s, v1.McpServerStdio) else {**_wire(s), "type": "stdio"}
            for s in servers or ()
        ]
        params = {"cwd": cwd, "mcpServers": configs, "additionalDirectories": directories}
        if thread is None:
            request = v2.NewSessionRequest.model_validate(params)
        else:
            request = v2.ResumeSessionRequest.model_validate(
                {**params, "sessionId": thread, "replayFrom": {"type": "start"} if replay else None}
            )
        return await self.sessions.open(self.client, request, forms=self.forms)

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Server] | None = None,
        **_meta: object,
    ) -> v1.NewSessionResponse:
        session = await self._open(cwd, None, mcp_servers, additional_directories)
        return v1.NewSessionResponse(
            session_id=session.thread, config_options=_options(session.controls)
        )

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Server] | None = None,
        additional_directories: list[str] | None = None,
        **_meta: object,
    ) -> v1.LoadSessionResponse:
        session = await self._open(
            cwd, session_id, mcp_servers, additional_directories, replay=True
        )
        return v1.LoadSessionResponse(config_options=_options(session.controls))

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Server] | None = None,
        **_meta: object,
    ) -> v1.ResumeSessionResponse:
        session = await self._open(cwd, session_id, mcp_servers, additional_directories)
        return v1.ResumeSessionResponse(config_options=_options(session.controls))

    async def list_sessions(
        self, cwd: str | None = None, cursor: str | None = None, **_meta: object
    ) -> v1.ListSessionsResponse:
        if cursor is not None:
            raise RequestError(-32602, "Unknown session cursor.")
        return v1.ListSessionsResponse.model_validate(_wire(await self.sessions.listing(cwd)))

    async def close_session(self, session_id: str, **_meta: object) -> v1.CloseSessionResponse:
        await self.sessions.close(session_id)
        return v1.CloseSessionResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: object, **_meta: object
    ) -> v1.SetSessionConfigOptionResponse:
        session = self.sessions.get(session_id)
        session.require_idle()
        session.controls.set_value(config_id, value)
        return v1.SetSessionConfigOptionResponse(config_options=_options(session.controls))

    async def prompt(
        self, session_id: str, prompt: list[Block], **_meta: object
    ) -> v1.PromptResponse:
        session = self.sessions.get(session_id)
        blocks = v2.PromptRequest.model_validate(
            {"sessionId": session_id, "prompt": [_wire(b) for b in prompt]}
        )
        _, task = session.start(blocks.prompt)
        self.client.live.add(session_id)
        try:
            idle = await task
        finally:
            self.client.live.discard(session_id)
        if idle.stop_reason == "error":
            raise RequestError(-32603, self.client.errors.pop(session_id, "Py turn failed."))
        return v1.PromptResponse.model_validate(_wire(idle))

    async def cancel(self, session_id: str, **_meta: object) -> None:
        if session := self.sessions.active.get(session_id):
            session.cancel()
