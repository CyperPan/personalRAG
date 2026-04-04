"""Export user profile directly into Claude Code's memory system."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.profile import MasteryEntry, UserProfile
from knowledge_mastery.scoring.bayesian import decay_confidence


# Claude Code memory root
_CLAUDE_MEMORY_ROOT = Path.home() / ".claude" / "projects"

# Memory index entry marker so we can find/update our line
_INDEX_MARKER = "knowledge_profile"


def _find_memory_dir(project_dir: str | Path | None = None) -> Path:
    """Locate the Claude Code memory directory for a project.

    If project_dir is None, uses the global (home) memory dir.
    Claude Code encodes paths like: -Users-zhiyuanpan/memory/
    """
    if project_dir:
        # Encode path: /Users/foo → -Users-foo
        encoded = str(Path(project_dir).resolve()).replace("/", "-")
        return _CLAUDE_MEMORY_ROOT / encoded / "memory"
    # Global (home dir) memory
    encoded = str(Path.home().resolve()).replace("/", "-")
    return _CLAUDE_MEMORY_ROOT / encoded / "memory"


def format_claude_memory(
    profile: UserProfile,
    graph: KnowledgeGraph,
) -> str:
    """Format profile as a Claude Code memory file with proper frontmatter."""
    now = datetime.now()

    # Categorize entries
    knows_well: list[tuple[str, str, float]] = []
    knows_somewhat: list[tuple[str, str, float]] = []
    doesnt_know: list[tuple[str, str, float]] = []
    uncertain: list[tuple[str, str]] = []

    for node_id, entry in profile.mastery.items():
        decayed = decay_confidence(entry, now)
        node = graph.nodes.get(node_id)
        name = node.name if node else node_id

        if decayed.confidence < 0.3:
            uncertain.append((node_id, name))
        elif decayed.score > 0.8:
            knows_well.append((node_id, name, decayed.score))
        elif decayed.score >= 0.5:
            knows_somewhat.append((node_id, name, decayed.score))
        else:
            doesnt_know.append((node_id, name, decayed.score))

    knows_well.sort(key=lambda x: x[2], reverse=True)
    knows_somewhat.sort(key=lambda x: x[2], reverse=True)
    doesnt_know.sort(key=lambda x: x[2])

    # Build description for frontmatter (concise summary for relevance matching)
    well_names = [name for _, name, _ in knows_well[:5]]
    desc_parts = []
    if well_names:
        desc_parts.append(f"Mastered: {', '.join(well_names)}")
    if doesnt_know:
        weak_names = [name for _, name, _ in doesnt_know[:3]]
        desc_parts.append(f"Weak: {', '.join(weak_names)}")
    description = "; ".join(desc_parts) if desc_parts else "Knowledge profile (no data yet)"

    lines = [
        "---",
        f"name: Knowledge Profile ({profile.user_id})",
        f"description: User knowledge mastery levels across ML/AI concepts — {description}",
        "type: user",
        "---",
        "",
        f"Knowledge mastery profile for adapting explanation depth. Updated {now.strftime('%Y-%m-%d')}.",
        "",
    ]

    if knows_well:
        lines.append("**Mastered** (skip explanations, give conclusions directly):")
        for _, name, score in knows_well:
            lines.append(f"- {name} ({score:.0%})")
        lines.append("")

    if knows_somewhat:
        lines.append("**Familiar** (mention key points briefly):")
        for _, name, score in knows_somewhat:
            lines.append(f"- {name} ({score:.0%})")
        lines.append("")

    if doesnt_know:
        lines.append("**Unfamiliar** (explain from basics or anchor to known concepts):")
        for _, name, score in doesnt_know:
            lines.append(f"- {name} ({score:.0%})")
        lines.append("")

    if uncertain:
        lines.append("**Uncertain** (use intermediate level, observe reaction):")
        for _, name in uncertain:
            lines.append(f"- {name}")
        lines.append("")

    if profile.tags:
        lines.append(f"**Archetype**: {', '.join(profile.tags)}")
        lines.append("")

    lines.append("**How to apply**: When explaining concepts to this user, check their mastery level above. "
                 "Skip what they already know, anchor explanations to their existing knowledge, "
                 "and explain unfamiliar topics from basics.")

    return "\n".join(lines)


def sync_to_claude_memory(
    profile: UserProfile,
    graph: KnowledgeGraph,
    project_dir: str | Path | None = None,
) -> Path:
    """Write the knowledge profile into Claude Code's memory system.

    Creates/updates the memory file and updates the MEMORY.md index.

    Args:
        profile: User profile to export.
        graph: Knowledge graph for node name resolution.
        project_dir: Project directory for scoped memory. None = home scope.

    Returns:
        Path to the written memory file.
    """
    memory_dir = _find_memory_dir(project_dir)
    memory_dir.mkdir(parents=True, exist_ok=True)

    # Write the memory file
    filename = f"{_INDEX_MARKER}_{profile.user_id}.md"
    file_path = memory_dir / filename
    content = format_claude_memory(profile, graph)
    file_path.write_text(content, encoding="utf-8")

    # Update MEMORY.md index
    _update_memory_index(memory_dir, filename, profile.user_id)

    return file_path


def _update_memory_index(
    memory_dir: Path,
    filename: str,
    user_id: str,
) -> None:
    """Add or update the knowledge profile entry in MEMORY.md."""
    index_path = memory_dir / "MEMORY.md"

    # Read existing index
    if index_path.exists():
        existing = index_path.read_text(encoding="utf-8")
    else:
        existing = ""

    entry_line = f"- [Knowledge Profile]({filename}) — ML/AI knowledge mastery levels for adaptive explanations"

    # Check if we already have an entry for this profile
    lines = existing.splitlines()
    updated = False
    for i, line in enumerate(lines):
        if _INDEX_MARKER in line and user_id in line:
            lines[i] = entry_line
            updated = True
            break
        if _INDEX_MARKER in line and filename in line:
            lines[i] = entry_line
            updated = True
            break

    if not updated:
        lines.append(entry_line)

    # Remove empty lines at end, add single trailing newline
    while lines and not lines[-1].strip():
        lines.pop()

    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
