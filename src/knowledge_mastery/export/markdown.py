"""Export/import user profile as a Markdown file for Obsidian notes."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.profile import MasteryEntry, UserProfile
from knowledge_mastery.scoring.bayesian import decay_confidence


def export_markdown(
    profile: UserProfile,
    graph: KnowledgeGraph,
) -> str:
    """Export profile as a human-readable and re-importable Markdown file.

    The format uses YAML frontmatter for metadata and structured tables
    for mastery entries, designed for Obsidian editing.
    """
    now = datetime.now()

    # Categorize entries
    knows_well: list[tuple[str, str, MasteryEntry]] = []  # (node_id, name, entry)
    knows_somewhat: list[tuple[str, str, MasteryEntry]] = []
    doesnt_know: list[tuple[str, str, MasteryEntry]] = []
    uncertain: list[tuple[str, str, MasteryEntry]] = []

    for node_id, entry in profile.mastery.items():
        decayed = decay_confidence(entry, now)
        node = graph.nodes.get(node_id)
        name = node.name if node else node_id

        if decayed.confidence < 0.3:
            uncertain.append((node_id, name, decayed))
        elif decayed.score > 0.8:
            knows_well.append((node_id, name, decayed))
        elif decayed.score >= 0.5:
            knows_somewhat.append((node_id, name, decayed))
        else:
            doesnt_know.append((node_id, name, decayed))

    knows_well.sort(key=lambda x: x[2].score, reverse=True)
    knows_somewhat.sort(key=lambda x: x[2].score, reverse=True)
    doesnt_know.sort(key=lambda x: x[2].score)
    uncertain.sort(key=lambda x: x[1])

    tags_str = ", ".join(profile.tags) if profile.tags else ""

    lines = [
        "---",
        f"user_id: {profile.user_id}",
        f"updated: {now.strftime('%Y-%m-%d %H:%M')}",
        f"tags: [{tags_str}]",
        "---",
        "",
        f"# Knowledge Profile - {profile.user_id}",
        "",
        "> **Usage**: Edit the `score` column (0.0-1.0) directly, then run `/load` in CLI to re-import.",
        "> Lines starting with `>` and empty sections are ignored on import.",
        "",
    ]

    def _add_section(
        title: str,
        entries: list[tuple[str, str, MasteryEntry]],
        show_score: bool = True,
    ) -> None:
        lines.append(f"## {title}")
        lines.append("")
        if not entries:
            lines.append("(empty)")
            lines.append("")
            return
        lines.append("| Concept | ID | Score | Confidence | Source |")
        lines.append("|---------|-----|-------|------------|--------|")
        for node_id, name, entry in entries:
            score_str = f"{entry.score:.2f}" if show_score else "?"
            lines.append(
                f"| {name} | `{node_id}` | {score_str} "
                f"| {entry.confidence:.2f} | {entry.source} |"
            )
        lines.append("")

    _add_section("Mastered", knows_well)
    _add_section("Familiar", knows_somewhat)
    _add_section("Unfamiliar", doesnt_know)
    _add_section("Uncertain", uncertain, show_score=True)

    # Summary stats
    total = len(profile.mastery)
    lines.append("## Stats")
    lines.append("")
    lines.append(f"- Total concepts tracked: {total}")
    lines.append(f"- Mastered: {len(knows_well)}")
    lines.append(f"- Familiar: {len(knows_somewhat)}")
    lines.append(f"- Unfamiliar: {len(doesnt_know)}")
    lines.append(f"- Uncertain: {len(uncertain)}")
    lines.append("")

    return "\n".join(lines)


# Regex to parse a table row: | Name | `node_id` | score | confidence | source |
_ROW_RE = re.compile(
    r"\|\s*(?P<name>[^|]+?)\s*"
    r"\|\s*`(?P<node_id>[^`]+)`\s*"
    r"\|\s*(?P<score>[0-9.?]+)\s*"
    r"\|\s*(?P<confidence>[0-9.?]+)\s*"
    r"\|\s*(?P<source>[^|]*?)\s*\|"
)

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---", re.DOTALL)
_TAGS_RE = re.compile(r"tags:\s*\[([^\]]*)\]")


def import_markdown(md_text: str) -> dict:
    """Parse a Markdown profile file back into structured data.

    Returns:
        dict with keys:
            - user_id: str
            - mastery: dict[node_id, score]
            - tags: list[str]
    """
    result: dict = {
        "user_id": None,
        "mastery": {},
        "tags": [],
    }

    # Parse frontmatter
    fm_match = _FRONTMATTER_RE.search(md_text)
    if fm_match:
        fm_text = fm_match.group(1)
        for line in fm_text.splitlines():
            line = line.strip()
            if line.startswith("user_id:"):
                result["user_id"] = line.split(":", 1)[1].strip()
            elif line.startswith("tags:"):
                tags_match = _TAGS_RE.search(line)
                if tags_match:
                    raw = tags_match.group(1).strip()
                    if raw:
                        result["tags"] = [t.strip() for t in raw.split(",") if t.strip()]

    # Parse table rows
    for line in md_text.splitlines():
        row_match = _ROW_RE.match(line)
        if not row_match:
            continue
        node_id = row_match.group("node_id")
        score_str = row_match.group("score")
        # Skip header separator or invalid scores
        if score_str == "?" or not score_str.replace(".", "").isdigit():
            continue
        try:
            score = float(score_str)
        except ValueError:
            continue
        if 0.0 <= score <= 1.0:
            result["mastery"][node_id] = score

    return result


def save_markdown_file(
    profile: UserProfile,
    graph: KnowledgeGraph,
    output_dir: str | Path,
    filename: str | None = None,
) -> Path:
    """Export profile to a Markdown file in the specified directory.

    Args:
        profile: The user profile to export.
        graph: The knowledge graph.
        output_dir: Directory to save the file (e.g. obs_note folder).
        filename: Optional filename. Defaults to 'knowledge_profile_{user_id}.md'.

    Returns:
        Path to the saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f"knowledge_profile_{profile.user_id}.md"

    file_path = output_dir / filename
    content = export_markdown(profile, graph)
    file_path.write_text(content, encoding="utf-8")
    return file_path


def load_markdown_file(file_path: str | Path) -> dict:
    """Load and parse a Markdown profile file.

    Args:
        file_path: Path to the Markdown file.

    Returns:
        Parsed data dict (same as import_markdown).

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Profile file not found: {file_path}")
    content = file_path.read_text(encoding="utf-8")
    return import_markdown(content)
