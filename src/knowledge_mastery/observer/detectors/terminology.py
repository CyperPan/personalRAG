"""Detects correct use of domain terminology in natural context."""

from __future__ import annotations

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)


class TerminologyDetector:
    """Detects when user correctly uses domain-specific terminology.

    Heuristic: if the user mentions a concept by name/alias in a statement
    (not a question), they likely have at least some familiarity.
    """

    def detect(
        self,
        user_id: str,
        text: str,
        role: str,
        graph: KnowledgeGraph,
    ) -> list[ObservationEvent]:
        # Skip if this looks like a question (handled by BasicQuestionDetector)
        if "?" in text or "？" in text:
            return []

        # Minimum text length to avoid false positives on short messages
        if len(text) < 20:
            return []

        node_ids = graph.find_matching_nodes(text)
        if not node_ids:
            return []

        return [
            ObservationEvent(
                user_id=user_id,
                node_ids=node_ids,
                signal_strength=SignalStrength.WEAK,
                signal_direction=SignalDirection.KNOWS,
                evidence_type="uses_terminology",
                raw_excerpt=text[:200],
                confidence_modifier=0.6,
            )
        ]
