"""Uses an LLM (via litellm) to analyze conversation text and extract knowledge signals."""

from __future__ import annotations

import json
import logging

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an expert at analyzing conversation text to identify knowledge signals.
Given a conversation turn (and optionally prior context), determine what knowledge
domains/concepts the text reveals about the user.

Respond with a JSON array of objects, each with:
- "concept": a short concept or domain name (e.g. "transformers", "backpropagation", "distributed training")
- "direction": either "KNOWS" or "DOESNT_KNOW"
- "reasoning": one sentence explaining why

If you cannot identify any knowledge signals, return an empty array: []

IMPORTANT: Respond ONLY with the JSON array, no other text.
"""

_USER_PROMPT_TEMPLATE = """\
Analyze the following conversation text and extract knowledge signals about the user.

{context_section}Current message (role: {role}):
{text}
"""

_STRENGTH_MAP = {
    "KNOWS": SignalStrength.MEDIUM,
    "DOESNT_KNOW": SignalStrength.MEDIUM,
}

_DIRECTION_MAP = {
    "KNOWS": SignalDirection.KNOWS,
    "DOESNT_KNOW": SignalDirection.DOESNT_KNOW,
}


class LLMDetector:
    """Detects knowledge signals by sending conversation text to an LLM."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model

    def detect(
        self,
        user_id: str,
        text: str,
        role: str,
        graph: KnowledgeGraph,
        context: str | None = None,
    ) -> list[ObservationEvent]:
        try:
            import litellm
        except ImportError:
            logger.warning("litellm not installed; LLMDetector returning empty results")
            return []

        context_section = ""
        if context:
            context_section = f"Prior conversation context:\n{context}\n\n"

        user_prompt = _USER_PROMPT_TEMPLATE.format(
            context_section=context_section,
            role=role,
            text=text,
        )

        try:
            response = litellm.completion(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=1024,
            )
            raw_content = response.choices[0].message.content.strip()
        except Exception:
            logger.exception("LLM API call failed in LLMDetector")
            return []

        try:
            signals = json.loads(raw_content)
        except json.JSONDecodeError:
            logger.warning("LLMDetector: could not parse LLM response as JSON: %s", raw_content[:200])
            return []

        if not isinstance(signals, list):
            logger.warning("LLMDetector: expected JSON array, got %s", type(signals).__name__)
            return []

        events: list[ObservationEvent] = []
        for signal in signals:
            if not isinstance(signal, dict):
                continue
            concept = signal.get("concept", "")
            direction_str = signal.get("direction", "")
            if direction_str not in _DIRECTION_MAP:
                continue

            # Try to match the concept against the knowledge graph
            node_ids = graph.find_matching_nodes(concept)
            if not node_ids:
                # Also try exact alias resolution
                resolved = graph.resolve_alias(concept)
                if resolved:
                    node_ids = [resolved]

            if not node_ids:
                continue

            events.append(ObservationEvent(
                user_id=user_id,
                node_ids=node_ids,
                signal_strength=_STRENGTH_MAP[direction_str],
                signal_direction=_DIRECTION_MAP[direction_str],
                evidence_type="llm_analysis",
                raw_excerpt=text[:200],
                confidence_modifier=0.7,
            ))

        return events
