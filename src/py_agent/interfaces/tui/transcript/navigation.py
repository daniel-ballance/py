"""Navigate the laid-out transcript, including cards restored from a snapshot."""

from textual.widget import Widget

from py_agent.config.keybindings import DEFAULTS
from py_agent.interfaces.tui.transcript.widgets import UserMessageCard

PROMPT_KEYS = {
    DEFAULTS[name][0]: name for name in ("tui.altScreen.previousPrompt", "tui.altScreen.nextPrompt")
}


def navigate_transcript(transcript: Widget, action: str) -> None:
    """Use the viewport top as the anchor, skipping a prompt already aligned there."""
    if action.endswith("Prompt"):
        positions = (card.virtual_region.y for card in transcript.query(UserMessageCard))
        current = transcript.scroll_y
        if action == "tui.altScreen.previousPrompt":
            target = max((y for y in positions if y < current), default=current)
        else:
            target = min((y for y in positions if y > current), default=current)
        transcript.scroll_to(y=target, animate=False)
        return

    distance = 1
    if action.startswith("tui.altScreen.halfPage"):
        distance = max(1, transcript.scrollable_content_region.height // 2)
    transcript.scroll_relative(y=-distance if action.endswith("Up") else distance, animate=False)
