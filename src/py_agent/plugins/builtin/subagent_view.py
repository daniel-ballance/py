"""Render live Harness task snapshots and conversation-scoped task reports."""

import asyncio

from pydantic_ai.messages import ModelMessage, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai_harness.sub_agents import DelegationTask, DelegationTasks, ParentMessagePart

from py_agent.plugins.pricing import messages_cost
from py_agent.protocol import PanelView

type CostCache = dict[str, tuple[tuple[int, float | None], float]]


def _transcript(messages: list[ModelMessage]) -> str:
    """Render only the selected task's public steps, excluding private reasoning."""
    lines = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, ParentMessagePart):
                lines.append(f"Task  {part.content}")
            elif isinstance(part, TextPart):
                lines.append(f"Assistant  {part.content}")
            elif isinstance(part, ToolCallPart) and part.ui_visibility in (None, "public"):
                lines.append(f"→ {part.tool_name}  {part.args_as_json_str()[:1500]}")
            elif isinstance(part, ToolReturnPart) and part.ui_visibility in (None, "public"):
                lines.append(f"← {part.tool_name}  {str(part.content)[:1500]}")
    return "\n\n".join(lines)


def _summary(task: DelegationTask) -> str:
    name = task.agent_name + (f" · {task.model}" if task.model is not None else "")
    return f"{task.id[:8]}  {name}  {' '.join(task.prompt.split())[:100]}"


def _activity(owner: DelegationTasks, task: DelegationTask) -> str:
    snapshot = owner.snapshot(task.id)
    if snapshot.pending_question is not None:
        return f"Asked parent · {' '.join(snapshot.pending_question.split())[:120]}"
    if snapshot.recent_tool_calls:
        return snapshot.recent_tool_calls[-1].tool_name
    return "Working"


def _heading(owner: DelegationTasks, task: DelegationTask) -> str:
    snapshot = owner.snapshot(task.id)
    usage = snapshot.usage or task.usage
    lines = [f"{task.agent_name} · {task.id}"]
    stats = [task.outcome or task.status, f"{snapshot.elapsed_seconds:.1f}s"]
    if task.model is not None:
        stats.append(task.model)
    if usage is not None:
        stats.append(f"{usage.total_tokens:,} tokens")
    lines.append(" · ".join(stats))
    return "\n".join(lines)


async def _task_cost(owner: DelegationTasks, task: DelegationTask, cache: CostCache) -> float:
    """Price a running task each time; cache a settled one by generation and finish time."""
    if task.status == "running":
        return messages_cost(owner.history(task.id))
    version = (task.generation, task.finished_at)
    cached = cache.get(task.id)
    if cached is not None and cached[0] == version:
        return cached[1]
    cost = messages_cost(await asyncio.to_thread(owner.history, task.id))
    cache[task.id] = (version, cost)
    return cost


def _footer(owner: DelegationTasks, tasks: list[DelegationTask], cost: float) -> str:
    """Count tasks as ▸ running, ? waiting on the parent, ✓ ok and ✗ otherwise settled."""
    counts = dict.fromkeys(("▸", "?", "✓", "✗"), 0)
    for task in tasks:
        if task.status == "running":
            counts["?" if owner.snapshot(task.id).pending_question is not None else "▸"] += 1
        else:
            counts["✓" if task.outcome == "ok" else "✗"] += 1
    parts = [f"{mark} {count}" for mark, count in counts.items() if count]
    return " · ".join(["subagents " + parts[0], *parts[1:], f"${cost:.3f}"])


async def task_panel(
    owner: DelegationTasks, thread: str, argument: str, costs: CostCache | None = None
) -> PanelView:
    """Display only this parent's tasks, with unique task prefixes for inspection and stop."""
    tasks = sorted(
        (t for t in owner.records.values() if t.conversation_id == thread),
        key=lambda t: t.started_at,
        reverse=True,
    )
    detail = ""
    argument = argument.strip()
    if argument:
        cancel = argument.startswith("cancel ")
        prefix = argument.removeprefix("cancel ").strip()
        matches = [task for task in tasks if task.id.startswith(prefix)]
        if len(matches) != 1:
            msg = "Use /subagents [cancel] <unique task id or prefix> from this session."
            raise ValueError(msg)
        task = matches[0]
        if cancel and task.status == "running":
            await owner.cancel(task.id)
        heading = _heading(owner, task)
        result = _activity(owner, task) if task.status == "running" else task.output
        notice = f"{heading}\n{task.prompt}\n{result}"
        if not cancel:
            history = (
                owner.history(task.id)
                if task.status == "running"
                else await asyncio.to_thread(owner.history, task.id)
            )
            detail = heading + "\n\n" + (_transcript(history) or task.prompt)
            if task.status == "running" or task.outcome != "ok":
                detail += f"\n\n{result}"
    else:
        notice = "\n".join(f"{t.outcome or t.status}  {_summary(t)}" for t in tasks)
    view = PanelView(detail=detail, notice=notice or "No subagents in this session.")
    if tasks:
        cache = costs if costs is not None else {}
        view.cost_usd = sum([await _task_cost(owner, task, cache) for task in tasks])
        view.footer = _footer(owner, tasks, view.cost_usd)
    running = [t for t in tasks if t.status == "running"]
    if running:
        view.refresh = True
        rows = [f"Subagents   {len(running)} running · {len(tasks) - len(running)} finished"]
        view.row_styles.append("heading")
        for task in running[:4]:
            rows.extend([f"  ▸ {_summary(task)}", f"    └ {_activity(owner, task)}"])
            view.row_styles.extend(["active", "muted"])
        view.text = "\n".join(rows)
    return view
