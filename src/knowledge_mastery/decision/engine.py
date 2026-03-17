"""Output decision engine — determines explanation strategy per concept."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.profile import UserProfile


class ExplanationStrategy(Enum):
    SKIP = "skip"  # User knows well → give conclusion directly
    BRIEF = "brief"  # User somewhat knows → mention briefly
    FULL = "full"  # User doesn't know, no anchor → explain from basics
    ANCHOR = "anchor"  # User doesn't know, but has nearby known concept → analogize
    UNCERTAIN = "uncertain"  # Not enough data → use intermediate level, observe


@dataclass
class ExplanationPlan:
    target_node_id: str
    strategy: ExplanationStrategy
    anchor_node_id: str | None = None
    anchor_path: list[str] | None = None
    context_hint: str = ""


def decide(
    graph: KnowledgeGraph,
    profile: UserProfile,
    target_node_id: str,
) -> ExplanationPlan:
    """Decide how to explain a concept to the user."""
    entry = profile.get_mastery(target_node_id)
    node = graph.nodes.get(target_node_id)
    node_name = node.name if node else target_node_id

    # Low confidence → uncertain, default to intermediate
    if entry.confidence < 0.4:
        return ExplanationPlan(
            target_node_id=target_node_id,
            strategy=ExplanationStrategy.UNCERTAIN,
            context_hint=(
                f"Uncertain about user's knowledge of '{node_name}'. "
                f"Explain at intermediate level, gauge reaction."
            ),
        )

    # High mastery + good confidence → skip
    if entry.score > 0.8 and entry.confidence >= 0.6:
        return ExplanationPlan(
            target_node_id=target_node_id,
            strategy=ExplanationStrategy.SKIP,
            context_hint=f"User knows '{node_name}' well. Give conclusion directly.",
        )

    # Medium mastery → brief
    if entry.score >= 0.5:
        return ExplanationPlan(
            target_node_id=target_node_id,
            strategy=ExplanationStrategy.BRIEF,
            context_hint=(
                f"User has partial knowledge of '{node_name}'. "
                f"Mention key points briefly."
            ),
        )

    # Low mastery → try to find an anchor
    anchor_id = find_nearest_known(graph, profile, target_node_id)
    if anchor_id:
        path = graph.shortest_path(anchor_id, target_node_id)
        anchor_node = graph.nodes.get(anchor_id)
        anchor_name = anchor_node.name if anchor_node else anchor_id
        path_names = [
            graph.nodes[nid].name if nid in graph.nodes else nid
            for nid in (path or [])
        ]
        return ExplanationPlan(
            target_node_id=target_node_id,
            strategy=ExplanationStrategy.ANCHOR,
            anchor_node_id=anchor_id,
            anchor_path=path,
            context_hint=(
                f"User doesn't know '{node_name}' but knows '{anchor_name}'. "
                f"Explain by building from '{anchor_name}' "
                f"through {' → '.join(path_names)}."
            ),
        )

    # No anchor found → full explanation
    return ExplanationPlan(
        target_node_id=target_node_id,
        strategy=ExplanationStrategy.FULL,
        context_hint=f"User likely doesn't know '{node_name}'. Explain from basics.",
    )


def find_nearest_known(
    graph: KnowledgeGraph,
    profile: UserProfile,
    target_node_id: str,
    min_score: float = 0.7,
    min_confidence: float = 0.5,
) -> str | None:
    """BFS backward through prerequisites to find the nearest concept the user knows.

    Returns the node_id of the nearest known concept, or None.
    """
    visited: set[str] = set()
    queue: deque[str] = deque()

    # Start from target's prerequisites
    for prereq_id, _ in graph.prerequisites_of(target_node_id):
        queue.append(prereq_id)

    while queue:
        node_id = queue.popleft()
        if node_id in visited:
            continue
        visited.add(node_id)

        entry = profile.get_mastery(node_id)
        if entry.score >= min_score and entry.confidence >= min_confidence:
            return node_id

        # Continue searching further back
        for prereq_id, _ in graph.prerequisites_of(node_id):
            queue.append(prereq_id)

    return None
