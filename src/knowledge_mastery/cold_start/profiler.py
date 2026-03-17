"""Cold start profiler — select high-discrimination questions to quickly profile a new user."""

from __future__ import annotations

import math
from dataclasses import dataclass

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.profile import UserProfile


@dataclass
class ColdStartQuestion:
    node_id: str
    node_name: str
    domain: str
    info_gain: float
    prompt: str  # Natural language question to ask the user


def select_questions(
    graph: KnowledgeGraph,
    profile: UserProfile,
    max_questions: int = 5,
) -> list[ColdStartQuestion]:
    """Select questions that maximize expected information gain."""
    candidates: list[tuple[float, str]] = []

    for node_id, node in graph.nodes.items():
        if node_id in profile.mastery:
            continue  # already have data

        reachable = len(graph.transitive_dependents(node_id))
        info_gain = node.discrimination_power * math.log1p(reachable)
        candidates.append((info_gain, node_id))

    candidates.sort(key=lambda x: x[0], reverse=True)

    # Diversify across domains
    selected: list[ColdStartQuestion] = []
    domains_seen: set[str] = set()

    for info_gain, node_id in candidates:
        if len(selected) >= max_questions:
            break

        node = graph.nodes[node_id]
        # Allow at most half the questions from one domain
        if node.domain_id in domains_seen and len(selected) >= max_questions // 2:
            continue

        selected.append(ColdStartQuestion(
            node_id=node_id,
            node_name=node.name,
            domain=node.domain_id,
            info_gain=info_gain,
            prompt=f"Are you familiar with {node.name}?",
        ))
        domains_seen.add(node.domain_id)

    return selected
