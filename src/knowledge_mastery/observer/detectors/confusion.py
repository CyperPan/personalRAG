"""Detects when user is confused about a topic."""

from __future__ import annotations

import re

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)

# English confusion patterns
_CONFUSION_PATTERNS = [
    re.compile(r"\bi\s+(?:don'?t|do not)\s+(?:get|understand)\s+(?:it|this|that)?", re.IGNORECASE),
    re.compile(r"\bi'?m\s+(?:confused|lost|stuck)", re.IGNORECASE),
    re.compile(r"\bcan\s+you\s+(?:explain|clarify)\s+(?:(?:that|this|it)\s+)?again", re.IGNORECASE),
    re.compile(r"\bstill\s+(?:don'?t|do not)\s+(?:get|understand)", re.IGNORECASE),
    re.compile(r"\btoo\s+(?:complex|complicated|confusing|hard\s+to\s+understand)", re.IGNORECASE),
    re.compile(r"\bwhat\s+do\s+you\s+mean\b", re.IGNORECASE),
    re.compile(r"\bi'?m\s+not\s+(?:sure\s+(?:i\s+)?(?:understand|follow|get)|following)", re.IGNORECASE),
    re.compile(r"\bcould\s+you\s+(?:simplify|break\s+(?:it|that)\s+down)", re.IGNORECASE),
    re.compile(r"\bthis\s+(?:is\s+)?(?:confusing|over\s+my\s+head)", re.IGNORECASE),
]

# Chinese confusion patterns
_CONFUSION_PATTERNS_ZH = [
    re.compile(r"还是不明白"),
    re.compile(r"(?:我)?不太?(?:理解|懂|明白)"),
    re.compile(r"能再解释一下吗"),
    re.compile(r"太复杂了"),
    re.compile(r"没[听看]懂"),
    re.compile(r"(?:什么|啥)意思"),
    re.compile(r"搞不清楚"),
    re.compile(r"有点(?:晕|迷糊|混乱)"),
]


class ConfusionDetector:
    """Detects when user expresses confusion about a topic."""

    def detect(
        self,
        user_id: str,
        text: str,
        role: str,
        graph: KnowledgeGraph,
        context: str | None = None,
    ) -> list[ObservationEvent]:
        # Only analyse user messages
        if role != "user":
            return []

        is_confused = False
        for pattern in _CONFUSION_PATTERNS + _CONFUSION_PATTERNS_ZH:
            if pattern.search(text):
                is_confused = True
                break

        if not is_confused:
            return []

        # Try to find what the user is confused about
        node_ids = graph.find_matching_nodes(text)

        # If confusion text itself doesn't mention a specific concept,
        # try to find the concept from prior context (e.g. the AI's explanation)
        if context and not node_ids:
            node_ids = graph.find_matching_nodes(context)

        if not node_ids:
            return []

        return [
            ObservationEvent(
                user_id=user_id,
                node_ids=node_ids,
                signal_strength=SignalStrength.MEDIUM,
                signal_direction=SignalDirection.DOESNT_KNOW,
                evidence_type="user_confused",
                raw_excerpt=text[:200],
                confidence_modifier=0.8,
            )
        ]
