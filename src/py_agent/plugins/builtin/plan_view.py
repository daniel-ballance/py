"""A compact live checklist and a complete, ordered transcript of each change."""

from collections import Counter
from typing import TYPE_CHECKING, Literal

from py_agent.protocol import PanelChange, PanelView
from py_agent.protocol.models import PlanStep

if TYPE_CHECKING:
    from pydantic_ai_harness.planning import PlanItem

MAX_VISIBLE_TASKS = 10
BAR_WIDTH = 12
_MARKS = {"in_progress": ">", "pending": " ", "blocked": "!", "completed": "X", "cancelled": "-"}
_STYLES: dict[str, Literal["active", "normal", "done", "cancelled"]] = {
    "in_progress": "active",
    "completed": "done",
    "cancelled": "cancelled",
}


def _row(number: int, item: PlanItem, width: int, *, live: bool) -> str:
    label = item.active_form if live and item.status == "in_progress" else ""
    text = " ".join((label or item.content).split())
    return f"  [{_MARKS[item.status]}] {number:>{width}}. {text}"


def _resolved(counts: Counter[str]) -> int:
    return counts["completed"] + counts["cancelled"]


def _window_start(items: list[PlanItem]) -> int:
    """Scroll a long plan so the first open step sits just below one finished step."""
    if len(items) <= MAX_VISIBLE_TASKS:
        return 0
    first_open = next(
        (i for i, item in enumerate(items) if item.status not in {"completed", "cancelled"}), 0
    )
    return max(0, min(first_open - 1, len(items) - MAX_VISIBLE_TASKS))


def render_tasks(items: list[PlanItem]) -> PanelView:
    """Show steps in the order they were planned, scrolled to the open work."""
    if not items:
        return PanelView(notice="No active plan items.")
    counts = Counter(item.status.value for item in items)
    resolved = _resolved(counts)
    progress = f"{resolved}/{len(items)}"
    width = len(str(len(items)))
    ordered = list(enumerate(items, 1))
    details = [_row(i, item, width, live=False) for i, item in ordered]
    details.append(
        f"{progress} resolved · {counts['completed']} completed · {counts['cancelled']} cancelled"
    )
    view = PanelView(notice="\n".join(details))
    if resolved == len(items):
        return view
    filled = BAR_WIDTH * resolved // len(items)
    bar = "━" * filled + "─" * (BAR_WIDTH - filled)
    active = counts["in_progress"]
    rows = [f"To do  {bar}  {progress}" + (f" · {active} in progress" if active else "")]
    view.row_styles.append("heading")
    start = _window_start(items)
    if start > 0:
        rows.append(f"  … {start} earlier step{'s' if start > 1 else ''} · /plan")
        view.row_styles.append("muted")
    for i, item in ordered[start : start + MAX_VISIBLE_TASKS]:
        rows.append(_row(i, item, width, live=True))
        view.row_styles.append(_STYLES.get(item.status, "normal"))
    hidden = Counter(item.status.value for _, item in ordered[start + MAX_VISIBLE_TASKS :])
    if hidden:
        more = ", ".join(f"{n} {status.replace('_', ' ')}" for status, n in hidden.items())
        rows.append(f"  … {more} · /plan")
        view.row_styles.append("muted")
    view.text = "\n".join(rows)
    view.badge = f"plan:{progress}"
    return view


def _describe_change(before: list[PlanItem], items: list[PlanItem]) -> str:
    if not items:
        return "Plan cleared"
    if not before:
        return "Plan created"
    previous = {item.id: item for item in before}
    changes = [(i, item) for i, item in enumerate(items, 1) if previous.get(item.id) != item]
    removed = set(previous).difference(item.id for item in items)
    if len(removed) == 1 and not changes:
        return "Step removed"
    if len(changes) == 1 and not removed:
        index, item = changes[0]
        old = previous.get(item.id)
        if old is None:
            return f"Added step {index}"
        if old.status != item.status:
            return f"Step {index} {item.status.replace('_', ' ')}"
    return "Plan updated"


def describe_change(before: list[PlanItem], items: list[PlanItem], *, compact: bool) -> PanelChange:
    label = _describe_change(before, items)
    if items:
        resolved = _resolved(Counter(item.status.value for item in items))
        label += f" · {resolved}/{len(items)} resolved"
    return PanelChange(
        summary=label,
        detail=render_tasks(items).notice,
        compact=compact,
        plan=[PlanStep(content=item.content, status=item.status.value) for item in items],
    )
