"""Session-local ACP controls backed by Py's runtime catalog."""

import asyncio
from dataclasses import dataclass

from acp import RequestError
from acp.experimental.v2 import schema as acp

from py_agent.config.providers import provider_label
from py_agent.protocol import AgentRuntime, ModelCatalogEntry, SessionInfo, parse_reasoning_level

type Option = acp.SelectSessionConfigOption | acp.BooleanSessionConfigOption
DISCOVERY_SECONDS = 5
T3_FAST_MODE_ID = "fastMode"


def _model_name(spec: str) -> str:
    provider, sep, model = spec.partition(":")
    return f"{provider_label(provider)}:{model}" if sep else spec


@dataclass
class Controls:
    info: SessionInfo
    models: dict[str, ModelCatalogEntry]
    model: str
    effort: str
    fast: bool | None = None

    @classmethod
    async def discover(cls, runtime: AgentRuntime, thread: str) -> Controls:
        info = runtime.session_info(thread)
        try:
            async with asyncio.timeout(DISCOVERY_SECONDS):
                rows = await runtime.catalog.list_models()
        except TimeoutError, OSError, RuntimeError:
            rows = []
        models = {row.spec: row for row in rows if row.available}
        models.setdefault(
            info.model,
            ModelCatalogEntry(
                spec=info.model,
                provider="",
                model_id=info.model,
                reasoning_levels=info.reasoning_levels,
            ),
        )
        result = cls(info, models, info.model, info.reasoning_effort)
        result._select(info.model)
        return result

    @property
    def override(self) -> str | None:
        return self.model if self.model != self.info.model else None

    @property
    def levels(self) -> list[str]:
        return self.models[self.model].reasoning_levels or self.info.reasoning_levels

    def _select(self, model: str) -> None:
        self.model = model
        self.fast = None
        if self.effort not in self.levels:
            self.effort = self.levels[0] if self.levels else "off"

    def set_value(self, key: str, value: object) -> None:
        if key == "model" and isinstance(value, str) and value in self.models:
            if value != self.model:
                self._select(value)
        elif (
            key == "reasoning"
            and isinstance(value, str)
            and value in self.levels
            and parse_reasoning_level(value) is not None
        ):
            self.effort = value
        elif (
            key in (T3_FAST_MODE_ID, "fast")
            and isinstance(value, bool)
            and self.models[self.model].fast_supported is True
        ):
            self.fast = value
        else:
            raise RequestError(-32602, "Unsupported session configuration option or value.")

    def options(self) -> list[Option]:
        options: list[Option] = [
            acp.SelectSessionConfigOption(
                config_id="model",
                category="model",
                name="Model",
                current_value=self.model,
                options=[
                    acp.SessionConfigSelectOption(value=row.spec, name=_model_name(row.spec))
                    for row in self.models.values()
                ],
            )
        ]
        if self.levels:
            options.append(
                acp.SelectSessionConfigOption(
                    config_id="reasoning",
                    category="thought_level",
                    name="Reasoning",
                    current_value=self.effort,
                    options=[
                        acp.SessionConfigSelectOption(
                            value=item, name="Extra" if item == "xhigh" else item.title()
                        )
                        for item in self.levels
                    ],
                )
            )
        row = self.models[self.model]
        if row.fast_supported is True:
            options.append(
                acp.BooleanSessionConfigOption(
                    config_id=T3_FAST_MODE_ID,
                    category="model_config",
                    name="Fast",
                    current_value=row.fast_mode if self.fast is None else self.fast,
                )
            )
        return options


async def commands(runtime: AgentRuntime) -> list[acp.AvailableCommand]:
    return [
        acp.AvailableCommand(
            name="compact",
            description="Compact conversation history",
            input=acp.TextAvailableCommandInput(hint="Optional focus"),
        ),
        *(
            acp.AvailableCommand(
                name=f"skill:{skill.name}",
                description=skill.description,
                input=acp.TextAvailableCommandInput(hint="Arguments"),
            )
            for skill in await runtime.list_skill_summaries()
            if skill.user_invocable
        ),
    ]
