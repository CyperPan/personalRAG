"""Detects when user corrects the AI, a strong signal for KNOWS."""

from __future__ import annotations

import re

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)

# English correction patterns
_CORRECTION_PATTERNS = [
    re.compile(r"\b(?:no|nah|nope),?\s+(?:actually|that'?s?\s+(?:not|wrong|incorrect))", re.IGNORECASE),
    re.compile(r"\bthat'?s?\s+(?:wrong|incorrect|not (?:right|correct|true|accurate))", re.IGNORECASE),
    re.compile(r"\bactually,?\s+(?:the correct|it'?s?|that'?s?|you'?re wrong)", re.IGNORECASE),
    re.compile(r"\byou'?re\s+(?:wrong|mistaken|incorrect)", re.IGNORECASE),
    re.compile(r"\bactually\s+the\s+correct\s+answer\s+is", re.IGNORECASE),
    re.compile(r"\bnot\s+quite[.,]", re.IGNORECASE),
    re.compile(r"\bthat'?s?\s+not\s+how\s+(?:it|that)\s+works", re.IGNORECASE),
]

# Chinese correction patterns
_CORRECTION_PATTERNS_ZH = [
    re.compile(r"不对[，,]"),
    re.compile(r"错了[，,]"),
    re.compile(r"不是这样"),
    re.compile(r"你说的?不对"),
    re.compile(r"你搞错了"),
    re.compile(r"其实[，,]"),
    re.compile(r"纠正一下"),
    re.compile(r"正确的(?:答案|说法)是"),
]


class CorrectionDetector:
    """Detects when user corrects the AI -- strongest signal for KNOWS."""

    def detect(
        self,
        user_id: str,
        text: str,
        role: str,
        graph: KnowledgeGraph,
        context: str | None = None,
    ) -> list[ObservationEvent]:
        # Only analyse user messages (corrections come from the user)
        if role != "user":
            return []

        # Check if the text matches any correction pattern
        is_correction = False
        for pattern in _CORRECTION_PATTERNS + _CORRECTION_PATTERNS_ZH:
            if pattern.search(text):
                is_correction = True
                break

        if not is_correction:
            return []

        # Extract knowledge nodes from the correction text.
        # Use the full text (which contains the user's corrected knowledge).
        node_ids = graph.find_matching_nodes(text)

        # If we have context (the AI's prior message), also search there
        # for additional relevant nodes.
        if context and not node_ids:
            node_ids = graph.find_matching_nodes(context)

        if not node_ids:
            return []

        return [
            ObservationEvent(
                user_id=user_id,
                node_ids=node_ids,
                signal_strength=SignalStrength.STRONG,
                signal_direction=SignalDirection.KNOWS,
                evidence_type="user_corrects_ai",
                raw_excerpt=text[:200],
                confidence_modifier=0.95,
            )
        ]
