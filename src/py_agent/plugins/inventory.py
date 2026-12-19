"""Retain discoverable metadata alongside active plugins and compare successful loads."""

from py_agent.protocol import PluginChanges, PluginInfo


class PluginInventory:
    def __init__(self) -> None:
        self.active: dict[str, PluginInfo] = {}
        self.diagnostics: list[PluginInfo] = []
        self._revisions: dict[str, int | None] = {}

    def record(self, info: PluginInfo, revision: int | None) -> None:
        if previous := self.active.get(info.name):
            self.diagnostics.append(
                previous.model_copy(
                    update={"state": "overridden", "detail": f"Replaced by {info.location}."}
                )
            )
        self.active[info.name] = info
        self._revisions[info.name] = revision

    @property
    def rows(self) -> list[PluginInfo]:
        return [*self.active.values(), *self.diagnostics]

    def changes_from(self, before: PluginInventory) -> PluginChanges:
        """Compare entry files in memory only, without sending code or fingerprints to clients."""
        old, new = before.active, self.active
        return PluginChanges(
            added=sorted(new.keys() - old.keys()),
            removed=sorted(old.keys() - new.keys()),
            changed=sorted(
                name
                for name in new.keys() & old.keys()
                if old[name] != new[name] or before._revisions[name] != self._revisions[name]
            ),
        )
