"""Exercise an installed wheel with deterministic usage and a gated summary provider."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import timedelta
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
    StatusBar,
    SystemNoticeCard,
)
from py_agent.protocol import ModelCatalogEntry, RunRequest


class GatedModel(FunctionModel):
    def __init__(self) -> None:
        super().__init__(
            stream_function=self.respond,
            profile=ModelProfile(
                context_window=10_000,
                default_cache_retention=timedelta(minutes=5),
                supports_compaction_on_demand=True,
                compaction_instructions="replaces_prompt",
            ),
        )
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self._stream_calls = 0

    @asynccontextmanager
    async def request_stream(self, messages, *args, **kwargs):
        self._stream_calls += 1
        compacted = any(isinstance(part, CompactionPart) for msg in messages for part in msg.parts)
        async with super().request_stream(messages, *args, **kwargs) as response:
            if not compacted:
                response.usage.input_tokens = 9010 if self.started.is_set() else 8100
                if self._stream_calls == 1:
                    response.usage.cache_read_tokens = 0
                    response.usage.cache_write_tokens = 8000
                else:
                    response.usage.cache_read_tokens = 8000
                    response.usage.cache_write_tokens = 1000
            elif self._stream_calls == 3:
                response.usage.input_tokens = 2500
                response.usage.cache_read_tokens = 1000
                response.usage.cache_write_tokens = 500
            else:
                response.usage.input_tokens = 2800
                response.usage.cache_read_tokens = 1500
                response.usage.cache_write_tokens = 200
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
        last = parts[-1]
        if isinstance(last, UserPromptPart) and last.content == "Recall":
            assert all(p.content != "BLUEBIRD" for p in parts if isinstance(p, UserPromptPart))
            yield next(p.encrypted_content for p in parts if isinstance(p, CompactionPart))
        elif isinstance(last, UserPromptPart) and last.content == "Inspect note":
            full_args = json.dumps({"code": 'note = await read_file(path="note.txt")\nnote\n'})
            split_at = full_args.index("\\nnote") + 2
            yield {
                0: DeltaToolCall(
                    name="run_code",
                    json_args=full_args[:split_at],
                    tool_call_id="spec_1",
                )
            }
            await asyncio.sleep(0.05)
            yield {0: DeltaToolCall(json_args=full_args[split_at:], tool_call_id="spec_1")}
        elif isinstance(last, ToolReturnPart):
            assert "diagnostic note" in str(last.content)
            yield "note checked"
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

    (Path.cwd() / "note.txt").write_text("diagnostic note\n", encoding="utf-8")
    session_diagnostics: dict[str, object] = {}
    async with app.run_test(size=(60, 18)) as pilot:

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
        await submit("Inspect note")
        assert app.query(AssistantMessageView).last().full_text == "note checked"
        await submit("/session")
        session_card = " ".join(str(app.query(SystemNoticeCard).last().render()).split())
        assert "drop 9.0k -> 1.0k (compaction)" in session_card, session_card
        assert "Speculative reads: claimed 1 (1 ready) · misses 0 · evictions 0" in session_card, (
            session_card
        )
        footer = str(app.query_one(StatusBar).render())
        assert "compaction" not in footer, footer
        assert "Speculative" not in footer, footer
        parent_diag = runtime.session_info(thread).diagnostics[0]
        assert parent_diag.cache[0].last_drop is not None
        session_diagnostics = {
            "drop_reason": parent_diag.cache[0].last_drop.reason,
            "claimed": parent_diag.claimed,
            "ready_at_claim": parent_diag.ready_at_claim,
            "misses": parent_diag.misses,
            "evictions": parent_diag.evictions,
            "footer_quiet": True,
        }
    async with LocalRuntime(settings, model=model) as reopened:
        snapshot = await reopened.load_messages_snapshot(thread)
        prompts = [m.content for m in snapshot.messages if m.role == "user"]
        assert prompts == [
            "BLUEBIRD",
            "Continue during preparation",
            "Recall",
            "Inspect note",
        ], prompts
    recall_cards = await recall_after_loss()
    print(
        json.dumps(
            {
                "worker_pending": True,
                "adopted": True,
                "recall": "BLUEBIRD",
                "searched_after_loss": "OSPREY",
                "recall_cards": recall_cards,
                "session_diagnostics": session_diagnostics,
            }
        )
    )


if __name__ == "__main__":
    asyncio.run(run())
