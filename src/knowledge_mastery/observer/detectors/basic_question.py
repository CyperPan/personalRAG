"""Detects basic questions indicating lack of knowledge: 'What is X?', 'How does X work?'."""

from __future__ import annotations

import re

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)

_BASIC_QUESTION_PATTERNS = [
    re.compile(r"(?:what (?:is|are|does)|how does|can you explain|explain)\s+(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(r"(?:什么是|.+是什么|怎么理解|如何理解|解释一下)\s*(.+?)(?:[？?。]|$)"),
]


class BasicQuestionDetector:
    """Detects when user asks basic questions about a concept."""

    def detect(
        self,
        user_id: str,
        text: str,
        role: str,
        graph: KnowledgeGraph,
    ) -> list[ObservationEvent]:
        events: list[ObservationEvent] = []

        for pattern in _BASIC_QUESTION_PATTERNS:
            for match in pattern.finditer(text):
                topic = match.group(1).strip()
                node_ids = graph.find_matching_nodes(topic)
                if node_ids:
                    events.append(ObservationEvent(
                        user_id=user_id,
                        node_ids=node_ids,
                        signal_strength=SignalStrength.STRONG,
                        signal_direction=SignalDirection.DOESNT_KNOW,
                        evidence_type="asks_basic_question",
                        raw_excerpt=match.group(0),
                        confidence_modifier=0.8,  # slightly lower: could be asking for someone else
                    ))

        return events
