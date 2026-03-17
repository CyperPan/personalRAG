"""Manages conversation history for multi-turn analysis."""

from __future__ import annotations

from collections import defaultdict

_MAX_HISTORY = 50


class ConversationContext:
    """Stores per-user conversation history in memory for multi-turn analysis."""

    def __init__(self) -> None:
        self._history: dict[str, list[dict]] = defaultdict(list)

    def add_turn(self, user_id: str, text: str, role: str) -> None:
        """Add a turn to the conversation history for a user."""
        turns = self._history[user_id]
        turns.append({"role": role, "text": text})
        # Drop oldest turns if history exceeds the limit
        if len(turns) > _MAX_HISTORY:
            self._history[user_id] = turns[-_MAX_HISTORY:]

    def get_context(self, user_id: str, max_turns: int = 10) -> list[dict]:
        """Get the most recent turns for a user.

        Returns a list of dicts like [{"role": "user", "text": "..."}, ...].
        """
        turns = self._history.get(user_id, [])
        return turns[-max_turns:] if max_turns < len(turns) else list(turns)

    def get_context_text(self, user_id: str, max_turns: int = 10) -> str:
        """Get a formatted string of recent conversation turns."""
        turns = self.get_context(user_id, max_turns)
        if not turns:
            return ""
        lines = []
        for turn in turns:
            lines.append(f"[{turn['role']}]: {turn['text']}")
        return "\n".join(lines)

    def clear(self, user_id: str) -> None:
        """Clear the conversation history for a user."""
        self._history.pop(user_id, None)
