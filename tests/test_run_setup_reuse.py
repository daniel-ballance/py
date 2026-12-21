"""Work every run would otherwise repeat is done once, and lookups stay free of the SDKs."""

from pydantic_ai.capabilities import AbstractCapability, CombinedCapability
from pydantic_ai.models import known_model_names
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai_harness.step_persistence import InMemoryStepStore
from pydantic_ai_harness.work_log import InMemoryWorkLogStore

from py_agent.plugins.builtin.mcp_session import McpSession
from py_agent.plugins.builtin.recall_capability import (
    RecordingWorkLog,
    WorkLogReader,
    build_recall_capabilities,
)
from py_agent.plugins.builtin.self_reload_capability import SelfReload
from py_agent.providers.profiles import codex_max_effort_profile, codex_model_profile

_MAX = "openai_responses_supports_max_reasoning_effort"


def _takes_max(profile: ModelProfile | None) -> bool:
    return dict[str, object](profile or {}).get(_MAX) is True


def _reader(capabilities: list[AbstractCapability[None]]) -> WorkLogReader:
    combined = capabilities[1]
    assert isinstance(combined, CombinedCapability)
    return next(c for c in combined.capabilities if isinstance(c, WorkLogReader))


def test_each_capability_builds_its_tool_schemas_once_and_shares_none() -> None:
    first, second = (
        build_recall_capabilities(InMemoryStepStore(), InMemoryWorkLogStore()) for _ in range(2)
    )
    recorder = first[0]
    assert isinstance(recorder, RecordingWorkLog)
    assert recorder.get_toolset() is None, "the reader tools must stay behind `recall`"
    reader = _reader(first).get_toolset()
    assert reader is not None
    assert reader is _reader(first).get_toolset()
    assert reader is not _reader(second).get_toolset()

    session = McpSession(servers={})
    assert session.get_toolset() is session.get_toolset()
    assert session.get_toolset() is not McpSession(servers={}).get_toolset()
    assert set(session.get_toolset().tools) == {
        "mcp_servers",
        "mcp_search",
        "mcp_describe",
        "mcp_call",
    }

    reload = SelfReload(enqueue=lambda _request: None)
    assert reload.get_toolset() is reload.get_toolset()
    assert reload.get_toolset() is not SelfReload(enqueue=lambda _request: None).get_toolset()
    assert list(reload.get_toolset().tools) == ["self_reload"]


def test_codex_max_effort_matches_what_the_openai_provider_reports() -> None:
    names = {name.partition(":")[2] for name in known_model_names() if name.startswith("openai:")}
    names |= {"gpt-5.5", "gpt-5.6", "gpt-6.3-astra", "o3", "not-a-model"}
    accepted = {name for name in names if _takes_max(codex_max_effort_profile(name))}
    assert accepted == {name for name in names if _takes_max(OpenAIProvider.model_profile(name))}
    assert {"gpt-5.6", "gpt-6.3-astra"} <= accepted
    assert not {"gpt-5.5", "o3", "not-a-model"} & accepted
    assert _takes_max(codex_model_profile("gpt-6.3-astra"))
