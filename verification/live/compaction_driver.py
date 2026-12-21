"""Exercise an installed wheel with deterministic usage and a gated summary provider."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic_ai.messages import CompactionPart, ModelResponse, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.profiles import ModelProfile
from textual.widgets import OptionList, Static

from py_agent.config import PySettings
from py_agent.core.session import LocalRuntime
from py_agent.interfaces.tui import PyApp
from py_agent.interfaces.tui.modals.model_modal import ModelPickerModal
from py_agent.interfaces.tui.tools.split_cards import NestedCard
from py_agent.interfaces.tui.transcript.widgets import (
    AssistantMessageView,
    Composer,
    SystemNoticeCard,
)
from py_agent.protocol import ModelCatalogEntry, RunRequest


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


class RecallModel(GatedModel):
    @asynccontextmanager
    async def request_stream(self, *args, **kwargs):
        """Report real usage: loading recall mid-turn must not cross the gated threshold."""
        async with super(GatedModel, self).request_stream(*args, **kwargs) as response:
            yield response

    async def compact_messages(self, request_context, *, instructions=None):
        assert instructions is None
        assert "OSPREY" in str(request_context.messages)
        return ModelResponse(
            parts=[CompactionPart(provider_name=self.system, encrypted_content="routing rules")],
            provider_name=self.system,
        )

    async def respond(self, messages, info):
        part = next(
            p for p in messages[-1].parts if isinstance(p, (UserPromptPart, ToolReturnPart))
        )
        if isinstance(part, UserPromptPart) and part.content == "What was the codename?":
            assert "OSPREY" not in str(messages)
            assert "search_conversation_history" not in info.instructions
            yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "recall"}')}
        elif isinstance(part, ToolReturnPart) and part.tool_name == "load_capability":
            assert "search_conversation_history" in str(messages[-1])
            code = 'await search_conversation_history(query="codename")'
            yield {0: DeltaToolCall(name="run_code", json_args=json.dumps({"code": code}))}
        elif isinstance(part, ToolReturnPart):
            assert "OSPREY" in part.content
            yield "OSPREY"
        else:
            yield "ack"


async def recall_after_loss() -> dict[str, dict[str, str]]:
    cards = {}
    settings = PySettings(workspace=Path.cwd())
    async with LocalRuntime(settings, model=RecallModel()) as runtime:
        request = RunRequest(thread_id="original", prompt="The codename is OSPREY")
        events = [event async for event in runtime.run_stream(request)]
        assert events
        assert (await runtime.compact_session("original")).compacted
        child = await runtime.fork_session("original")
    for replay in (False, True):
        runtime = LocalRuntime(settings, model=RecallModel())
        app = PyApp(runtime, settings, thread_id=child.thread_id)
        async with app.run_test(size=(60, 18)) as pilot:
            async with asyncio.timeout(6):
                await pilot.pause()
                if not replay:
                    app.query_one(Composer).load_text("What was the codename?")
                    await pilot.press("enter")
                while not app.query(NestedCard) or app.query_one(Composer).has_class("running"):
                    await pilot.pause()
                await pilot.pause()
                card = app.query_one(NestedCard)
                row = card.row
                header = str(card.query_one(".tool-header", Static).content)
                view = card.query_one(".tool-result", Static)
                assert not view.display
                assert header.startswith(f"✓ {row.summary}"), header
                assert row.summary == 'recall "codename" · 2 matches', row
                assert app.query(AssistantMessageView).last().full_text == "OSPREY"
                await pilot.press("ctrl+o")
                await pilot.pause()
                assert view.display
                assert "[run:" not in str(view.content)
                assert '"tool_call_id"' not in str(view.content)
                assert "User: The codename is OSPREY" in str(view.content), view.content
                cards["replay" if replay else "live"] = {
                    "collapsed": header,
                    "expanded": str(view.content).splitlines()[0],
                }
            if replay:
                models = [
                    ModelCatalogEntry(
                        spec=f"google-vertex:{name}",
                        provider="google-vertex",
                        model_id=name,
                        reasoning_levels=["high"],
                        context_window=200_000,
                    )
                    for name in ("gemini-pro-orchestrator", "gemini-pro-orchestrator-neon")
                ]
                modal = ModelPickerModal(models, models[0].spec, initial_query="gemini")
                app.push_screen(modal)
                await pilot.pause()
                options = modal.query_one(OptionList)
                labels = {str(opt.prompt)[2:] for opt in options.options}
                assert len(labels) == options.virtual_size.height == 2
                assert any("…-neon" in label for label in labels), labels
    return cards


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
    recall_cards = await recall_after_loss()
    print(
        json.dumps(
            {
                "worker_pending": True,
                "adopted": True,
                "recall": "BLUEBIRD",
                "searched_after_loss": "OSPREY",
                "recall_cards": recall_cards,
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(run())
