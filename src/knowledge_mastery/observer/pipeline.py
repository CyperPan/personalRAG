"""Observer pipeline — extracts knowledge signals from conversation turns."""

from __future__ import annotations

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import ObservationEvent
from knowledge_mastery.observer.context import ConversationContext
from knowledge_mastery.observer.detectors.basic_question import BasicQuestionDetector
from knowledge_mastery.observer.detectors.code_detector import CodeWritingDetector
from knowledge_mastery.observer.detectors.confusion import ConfusionDetector
from knowledge_mastery.observer.detectors.correction import CorrectionDetector
from knowledge_mastery.observer.detectors.explicit import ExplicitStatementDetector
from knowledge_mastery.observer.detectors.terminology import TerminologyDetector


class ObserverPipeline:
    """Runs all detectors over a conversation turn with multi-turn context."""

    def __init__(self, graph: KnowledgeGraph, enable_llm: bool = False) -> None:
        self.graph = graph
        self.context = ConversationContext()

        # Detectors that DON'T need context
        self._basic_detectors = [
            ExplicitStatementDetector(),
            BasicQuestionDetector(),
            CodeWritingDetector(),
            TerminologyDetector(),
        ]

        # Detectors that need prior AI message as context
        self._context_detectors = [
            CorrectionDetector(),
            ConfusionDetector(),
        ]

        if enable_llm:
            try:
                from knowledge_mastery.observer.detectors.llm_detector import LLMDetector
                self._basic_detectors.append(LLMDetector())
            except ImportError:
                pass

    def observe(
        self,
        user_id: str,
        text: str,
        role: str = "user",
    ) -> list[ObservationEvent]:
        """Process a conversation turn and return extracted signals."""
        # Always record turn for context (both user and assistant)
        self.context.add_turn(user_id, text, role)

        if role != "user":
            return []

        # Get last AI message as context for correction/confusion detectors
        last_ai_msg = self._get_last_ai_message(user_id)

        events: list[ObservationEvent] = []

        # Run basic detectors
        for detector in self._basic_detectors:
            events.extend(detector.detect(user_id, text, role, self.graph))

        # Run context-aware detectors with the last AI message
        for detector in self._context_detectors:
            events.extend(detector.detect(user_id, text, role, self.graph, context=last_ai_msg))

        return events

    def _get_last_ai_message(self, user_id: str) -> str | None:
        """Get the most recent assistant message from context."""
        turns = self.context.get_context(user_id)
        # Walk backwards to find the last assistant message before the current user turn
        for turn in reversed(turns[:-1]):  # exclude the just-added current turn
            if turn["role"] == "assistant":
                return turn["text"]
        return None
