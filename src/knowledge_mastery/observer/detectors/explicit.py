"""Detects explicit knowledge statements: 'I know X', 'I'm familiar with X', 'I don't know Y'."""

from __future__ import annotations

import re

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)

# Patterns for positive knowledge
_KNOWS_PATTERNS = [
    re.compile(r"(?:i|I)\s+(?:know|understand|am familiar with|'m familiar with|get)\s+(.+?)(?:\.|,|$)", re.IGNORECASE),
    re.compile(r"(?:i|I)\s+(?:have experience with|have worked with|use|used)\s+(.+?)(?:\.|,|$)", re.IGNORECASE),
    re.compile(r"(?:我|我了解|我懂|我熟悉|我会)\s*(.+?)(?:[。，,.]|$)"),
]

# Patterns for lack of knowledge
_DOESNT_KNOW_PATTERNS = [
    re.compile(r"(?:i|I)\s+(?:don't know|don't understand|am not familiar with|'m not familiar with|never used)\s+(.+?)(?:\.|,|$)", re.IGNORECASE),
    re.compile(r"(?:what is|what are|what's)\s+(.+?)(?:\?|$)", re.IGNORECASE),
    re.compile(r"(?:我不懂|我不了解|我不熟悉|我不会)\s*(.+?)(?:[。，,.]|$)"),
]


class ExplicitStatementDetector:
    """Detects when user explicitly states what they know or don't know."""

    def detect(
        self,
        user_id: str,
        text: str,
        role: str,
        graph: KnowledgeGraph,
    ) -> list[ObservationEvent]:
        events: list[ObservationEvent] = []

        for pattern in _KNOWS_PATTERNS:
            for match in pattern.finditer(text):
                topic = match.group(1).strip()
                node_ids = graph.find_matching_nodes(topic)
                if node_ids:
                    events.append(ObservationEvent(
                        user_id=user_id,
                        node_ids=node_ids,
                        signal_strength=SignalStrength.STRONG,
                        signal_direction=SignalDirection.KNOWS,
                        evidence_type="explicit_statement",
                        raw_excerpt=match.group(0),
                    ))

        for pattern in _DOESNT_KNOW_PATTERNS:
            for match in pattern.finditer(text):
                topic = match.group(1).strip()
                node_ids = graph.find_matching_nodes(topic)
                if node_ids:
                    events.append(ObservationEvent(
                        user_id=user_id,
                        node_ids=node_ids,
                        signal_strength=SignalStrength.STRONG,
                        signal_direction=SignalDirection.DOESNT_KNOW,
                        evidence_type="explicit_statement",
                        raw_excerpt=match.group(0),
                    ))

        return events
