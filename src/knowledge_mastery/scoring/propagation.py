"""Knowledge mastery propagation through the prerequisite DAG."""

from __future__ import annotations

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.profile import MasteryEntry, UserProfile


# Propagated confidence is halved (conservative inference)
PROPAGATION_CONFIDENCE_FACTOR = 0.5

# Only propagate "doesn't know" upward when score is below this
BLOCKING_THRESHOLD = 0.4


def propagate_downward(
    graph: KnowledgeGraph,
    profile: UserProfile,
    node_id: str,
) -> None:
    """If user knows X, propagate partial mastery to X's prerequisites.

    Rationale: knowing Transformer implies knowing Attention.
    """
    entry = profile.get_mastery(node_id)
    if entry.score < 0.6:  # only propagate positive knowledge
        return

    for prereq_id, strength in graph.prerequisites_of(node_id):
        propagated_score = entry.score * strength
        propagated_confidence = (
            entry.confidence * strength * PROPAGATION_CONFIDENCE_FACTOR
        )

        existing = profile.mastery.get(prereq_id)

        # Never overwrite direct observations or user edits.
        # NOTE: user_edit entries have the highest priority — the user knows
        # themselves best. These must NEVER be overwritten by observation
        # or propagation.
        if existing is not None and existing.source in ("observed", "user_edit"):
            continue

        # Only update if we have better confidence than existing propagation
        if existing is None or (
            existing.source == "propagated"
            and propagated_confidence > existing.confidence
        ):
            profile.mastery[prereq_id] = MasteryEntry(
                score=propagated_score,
                confidence=propagated_confidence,
                last_updated=entry.last_updated,
                observation_count=0,
                source="propagated",
            )
            # Recurse through DAG
            propagate_downward(graph, profile, prereq_id)


def propagate_upward(
    graph: KnowledgeGraph,
    profile: UserProfile,
    node_id: str,
) -> None:
    """If user doesn't know X, propagate doubt to X's dependents.

    Rationale: not knowing linear algebra → probably doesn't know matrix factorization.
    """
    entry = profile.get_mastery(node_id)
    if entry.score > BLOCKING_THRESHOLD:
        return

    for dependent_id, strength in graph.dependents_of(node_id):
        existing = profile.mastery.get(dependent_id)

        # Never overwrite direct observations or user edits.
        # NOTE: user_edit entries have the highest priority — the user knows
        # themselves best. These must NEVER be overwritten by observation
        # or propagation.
        if existing is not None and existing.source in ("observed", "user_edit"):
            continue

        blocking_score = entry.score  # can't exceed prerequisite mastery
        blocking_confidence = (
            entry.confidence * strength * PROPAGATION_CONFIDENCE_FACTOR * 0.8
        )

        if existing is None:
            profile.mastery[dependent_id] = MasteryEntry(
                score=blocking_score,
                confidence=blocking_confidence,
                last_updated=entry.last_updated,
                observation_count=0,
                source="propagated",
            )
            propagate_upward(graph, profile, dependent_id)
        elif existing.source == "propagated" and blocking_score < existing.score:
            profile.mastery[dependent_id] = MasteryEntry(
                score=blocking_score,
                confidence=blocking_confidence,
                last_updated=entry.last_updated,
                observation_count=0,
                source="propagated",
            )
            propagate_upward(graph, profile, dependent_id)


def propagate(
    graph: KnowledgeGraph,
    profile: UserProfile,
    node_id: str,
) -> None:
    """Run both propagation directions after an observation update."""
    entry = profile.get_mastery(node_id)
    if entry.score >= 0.6:
        propagate_downward(graph, profile, node_id)
    if entry.score <= BLOCKING_THRESHOLD:
        propagate_upward(graph, profile, node_id)
