"""Export user profile as compact text for system prompt injection."""

from __future__ import annotations

from datetime import datetime

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.profile import UserProfile
from knowledge_mastery.scoring.bayesian import decay_confidence


def export_profile(
    profile: UserProfile,
    graph: KnowledgeGraph,
    token_budget: int = 4096,
) -> str:
    """Export profile as a compact, token-efficient text block.

    Groups concepts by mastery level and includes an instruction line.
    """
    now = datetime.now()

    # Categorize all mastery entries
    knows_well: list[tuple[str, float]] = []
    knows_somewhat: list[tuple[str, float]] = []
    doesnt_know: list[tuple[str, float]] = []
    uncertain: list[str] = []

    for node_id, entry in profile.mastery.items():
        # Apply decay before export
        decayed = decay_confidence(entry, now)

        node = graph.nodes.get(node_id)
        name = node.name if node else node_id

        if decayed.confidence < 0.3:
            uncertain.append(name)
        elif decayed.score > 0.8:
            knows_well.append((name, decayed.score))
        elif decayed.score >= 0.5:
            knows_somewhat.append((name, decayed.score))
        else:
            doesnt_know.append((name, decayed.score))

    # Sort by score descending
    knows_well.sort(key=lambda x: x[1], reverse=True)
    knows_somewhat.sort(key=lambda x: x[1], reverse=True)
    doesnt_know.sort(key=lambda x: x[1])

    lines = [
        f'<user-knowledge-profile version="1" updated="{now.strftime("%Y-%m-%d")}">',
    ]

    if knows_well:
        items = ", ".join(f"{name} ({score:.2f})" for name, score in knows_well)
        lines.append(f"KNOWS WELL: {items}")

    if knows_somewhat:
        items = ", ".join(f"{name} ({score:.2f})" for name, score in knows_somewhat)
        lines.append(f"KNOWS SOMEWHAT: {items}")

    if doesnt_know:
        items = ", ".join(f"{name} ({score:.2f})" for name, score in doesnt_know)
        lines.append(f"DOESN'T KNOW: {items}")

    if uncertain:
        lines.append(f"UNCERTAIN: {', '.join(uncertain)}")

    if profile.tags:
        lines.append(f"ARCHETYPE: {', '.join(profile.tags)}")

    lines.append(
        "INSTRUCTION: Skip explanations for concepts in KNOWS WELL. "
        "For KNOWS SOMEWHAT, mention key points briefly. "
        "For DOESN'T KNOW, explain from nearest known concept using analogy. "
        "For UNCERTAIN, use intermediate level and observe reaction."
    )
    lines.append("</user-knowledge-profile>")

    result = "\n".join(lines)

    # Rough token budget check (1 token ≈ 4 chars for English)
    estimated_tokens = len(result) // 4
    if estimated_tokens > token_budget:
        # Truncate least important entries (uncertain first, then doesnt_know)
        # For MVP, just return what we have — token trimming in V1
        pass

    return result
