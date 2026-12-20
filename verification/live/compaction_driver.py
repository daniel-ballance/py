"""Exercise an installed wheel with deterministic usage and a gated summary provider."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic_ai.messages import CompactionPart, ModelResponse, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.profiles import ModelProfile

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.widgets import AssistantMessageView, Composer, SystemNoticeCard


class GatedModel(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=self.respond,
            profile=ModelProfile(
                context_window=10_000,
                supports_compaction_on_demand=True,
                compaction_instructions="replaces_prompt",
            ),
        )
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @asynccontextmanager
    async def request_stream(self, *args, **kwargs):
        async with super().request_stream(*args, **kwargs) as response:
            response.usage.input_tokens = 9010 if self.started.is_set() else 8100
            yield response

    async def compact_messages(self, request_context, *, instructions=None):
        assert instructions is None
        assert not self.started.is_set(), "unexpected inline request"
        self.started.set()
        await self.release.wait()
        fact = next(
            part.content
            for message in request_context.messages
            for part in message.parts
            if isinstance(part, UserPromptPart)
        )
        return ModelResponse(
            parts=[CompactionPart(provider_name=self.system, encrypted_content=fact)],
            provider_name=self.system,
        )

    async def respond(self, messages, info):
        _ = info
        parts = [p for m in messages for p in m.parts]
        if parts[-1].content == "Recall":
            assert all(p.content != "BLUEBIRD" for p in parts if isinstance(p, UserPromptPart))
            yield next(p.encrypted_content for p in parts if isinstance(p, CompactionPart))
        else:
            yield "ack"


async def run() -> None:
    settings = PySettings(workspace=Path.cwd(), enabled_plugins=("background_compaction",))
    model = GatedModel()
    runtime = LocalRuntime(settings, model=model)
    thread = "cutover"
    app = PyApp(runtime, settings, thread_id=thread)

    def stats():
        value = runtime.session_info(thread).background_compaction
        assert value is not None
        return value

    async with app.run_test() as pilot:

        async def submit(text: str) -> None:
            async with asyncio.timeout(4):
                app.query_one(Composer).load_text(text)
                await pilot.press("enter")
                while app.query_one(Composer).has_class("running"):
                    await pilot.pause()
                await pilot.pause()

        await submit("BLUEBIRD")
        await asyncio.wait_for(model.started.wait(), 3)
        await submit("Continue during preparation")
        assert app.query(AssistantMessageView).last().full_text == "ack"
        model.release.set()
        async with asyncio.timeout(3):
            while stats().state != "ready":
                await pilot.pause()
        await submit("Recall")
        assert stats().applied == 1
        assert app.query(AssistantMessageView).last().full_text == "BLUEBIRD"
        notes = [str(card.render()) for card in app.query(SystemNoticeCard)]
        assert notes.count("Context compacted") == 1, notes
    async with LocalRuntime(settings, model=model) as reopened:
        snapshot = await reopened.load_messages_snapshot(thread)
        prompts = [m.content for m in snapshot.messages if m.role == "user"]
        assert prompts == ["BLUEBIRD", "Continue during preparation", "Recall"], prompts
    print(json.dumps({"worker_pending": True, "adopted": True, "recall": "BLUEBIRD"}))


if __name__ == "__main__":
    asyncio.run(run())
