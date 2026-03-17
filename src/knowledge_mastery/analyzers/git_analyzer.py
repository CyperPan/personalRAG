"""Analyze git repository history to infer user knowledge."""

from __future__ import annotations

import logging
import subprocess
from datetime import datetime
from pathlib import Path

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)

logger = logging.getLogger(__name__)

# Map file extensions to likely knowledge areas
EXTENSION_MAP: dict[str, list[str]] = {
    ".py": ["python"],
    ".js": ["javascript"],
    ".ts": ["typescript", "javascript"],
    ".jsx": ["javascript", "react"],
    ".tsx": ["typescript", "react"],
    ".rs": ["rust"],
    ".go": ["go"],
    ".java": ["java"],
    ".cpp": ["c++"],
    ".c": ["c"],
    ".h": ["c", "c++"],
    ".rb": ["ruby"],
    ".php": ["php"],
    ".swift": ["swift"],
    ".kt": ["kotlin"],
    ".scala": ["scala"],
    ".r": ["r"],
    ".R": ["r"],
    ".sql": ["sql"],
    ".sh": ["bash", "shell"],
    ".css": ["css"],
    ".html": ["html"],
    ".vue": ["vue"],
    ".svelte": ["svelte"],
}

# Map import patterns to knowledge areas
IMPORT_PATTERNS: dict[str, list[str]] = {
    "torch": ["pytorch", "deep learning"],
    "tensorflow": ["tensorflow", "deep learning"],
    "sklearn": ["scikit-learn", "machine learning"],
    "scikit-learn": ["scikit-learn", "machine learning"],
    "transformers": ["transformer", "huggingface", "bert", "gpt"],
    "diffusers": ["diffusion", "stable diffusion"],
    "deepspeed": ["distributed training", "deepspeed"],
    "accelerate": ["distributed training"],
    "pandas": ["pandas", "data analysis"],
    "numpy": ["numpy", "linear algebra"],
    "scipy": ["scipy"],
    "matplotlib": ["matplotlib", "data visualization"],
    "flask": ["flask", "web development"],
    "django": ["django", "web development"],
    "fastapi": ["fastapi", "web development"],
    "react": ["react"],
    "vue": ["vue"],
    "angular": ["angular"],
    "docker": ["docker", "containerization"],
    "kubernetes": ["kubernetes"],
    "aws": ["aws", "cloud computing"],
    "gcp": ["google cloud", "cloud computing"],
    "azure": ["azure", "cloud computing"],
}


def _frequency_to_confidence(count: int) -> float:
    """Convert commit frequency to confidence modifier.

    1 commit = 0.3, 5+ = 0.6, 20+ = 0.9
    """
    if count >= 20:
        return 0.9
    if count >= 5:
        return 0.6
    return 0.3


def _run_git(args: list[str], cwd: str) -> str | None:
    """Run a git command and return stdout, or None on error."""
    try:
        result = subprocess.run(
            ["git"] + args,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.debug("git %s failed: %s", " ".join(args), result.stderr)
            return None
        return result.stdout
    except FileNotFoundError:
        logger.warning("git is not installed or not on PATH")
        return None
    except subprocess.TimeoutExpired:
        logger.warning("git command timed out: git %s", " ".join(args))
        return None
    except OSError as exc:
        logger.warning("OS error running git: %s", exc)
        return None


class GitAnalyzer:
    """Analyze git history to extract knowledge signals."""

    def __init__(self, graph: KnowledgeGraph) -> None:
        self.graph = graph

    def analyze(
        self,
        repo_path: str,
        user_id: str,
        max_commits: int = 200,
    ) -> list[ObservationEvent]:
        """Analyze git history to extract knowledge signals.

        Examines commit history for:
        - File extensions worked with (language signals)
        - Commit message keywords matching knowledge graph aliases
        - Import statements in diffs (library/framework signals)

        Returns a list of ObservationEvent with WEAK/KNOWS signals.
        """
        repo = Path(repo_path).resolve()
        if not (repo / ".git").exists():
            logger.info("Not a git repository: %s", repo)
            return []

        # Collect frequency counts per knowledge keyword
        keyword_counts: dict[str, int] = {}

        # Step 1: Get commit log (hashes + messages)
        log_output = _run_git(
            ["log", f"--max-count={max_commits}", "--format=%H %s"],
            cwd=str(repo),
        )
        if log_output is None:
            return []

        commits = [
            line.strip() for line in log_output.strip().splitlines() if line.strip()
        ]

        for line in commits:
            parts = line.split(" ", 1)
            if len(parts) < 2:
                continue
            commit_hash, message = parts

            # Step 2: Scan commit message for knowledge graph aliases
            matched_nodes = self.graph.find_matching_nodes(message)
            for node_id in matched_nodes:
                keyword_counts[node_id] = keyword_counts.get(node_id, 0) + 1

            # Step 3: Get changed files (extensions → language knowledge)
            diff_stat = _run_git(
                ["diff-tree", "--no-commit-id", "-r", "--name-only", commit_hash],
                cwd=str(repo),
            )
            if diff_stat is None:
                continue

            for file_line in diff_stat.strip().splitlines():
                file_line = file_line.strip()
                if not file_line:
                    continue

                # Extension-based signals
                ext = Path(file_line).suffix.lower()
                if ext in EXTENSION_MAP:
                    for keyword in EXTENSION_MAP[ext]:
                        node_id = self.graph.resolve_alias(keyword)
                        if node_id:
                            keyword_counts[node_id] = (
                                keyword_counts.get(node_id, 0) + 1
                            )

            # Step 4: Scan diff for import statements (sample only, not full diff)
            diff_output = _run_git(
                ["diff-tree", "-p", "--no-commit-id", commit_hash, "--", "*.py"],
                cwd=str(repo),
            )
            if diff_output:
                self._scan_imports(diff_output, keyword_counts)

        # Convert keyword counts to ObservationEvents
        events: list[ObservationEvent] = []
        for node_id, count in keyword_counts.items():
            confidence = _frequency_to_confidence(count)
            event = ObservationEvent(
                user_id=user_id,
                node_ids=[node_id],
                signal_strength=SignalStrength.WEAK,
                signal_direction=SignalDirection.KNOWS,
                evidence_type="git_history",
                raw_excerpt=f"Found {count} commit(s) related to {node_id}",
                confidence_modifier=confidence,
            )
            events.append(event)

        return events

    def _scan_imports(
        self,
        diff_text: str,
        keyword_counts: dict[str, int],
    ) -> None:
        """Scan diff text for Python import statements and map to knowledge nodes."""
        for line in diff_text.splitlines():
            # Only look at added lines
            if not line.startswith("+"):
                continue
            stripped = line.lstrip("+").strip()

            # Match "import X" or "from X import ..."
            if stripped.startswith("import ") or stripped.startswith("from "):
                for pattern, keywords in IMPORT_PATTERNS.items():
                    if pattern in stripped:
                        for keyword in keywords:
                            node_id = self.graph.resolve_alias(keyword)
                            if node_id:
                                keyword_counts[node_id] = (
                                    keyword_counts.get(node_id, 0) + 1
                                )
