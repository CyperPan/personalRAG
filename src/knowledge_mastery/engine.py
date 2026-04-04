"""Main entry point — orchestrates observer, scoring, decision, and storage."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from knowledge_mastery.cold_start.profiler import ColdStartQuestion, select_questions
from knowledge_mastery.decision.engine import ExplanationPlan, decide
from knowledge_mastery.export.compact import export_profile as _export_profile
from knowledge_mastery.export.claude_memory import sync_to_claude_memory
from knowledge_mastery.export.markdown import (
    load_markdown_file,
    save_markdown_file,
)
from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)
from knowledge_mastery.models.profile import MasteryEntry, UserProfile
from knowledge_mastery.observer.pipeline import ObserverPipeline
from knowledge_mastery.scoring.bayesian import update_mastery
from knowledge_mastery.scoring.propagation import propagate
from knowledge_mastery.storage.sqlite import SQLiteBackend


class KnowledgeMasteryEngine:
    """Main API for the Knowledge Mastery system."""

    def __init__(
        self,
        graph_dir: str | Path,
        db_path: str | Path = "knowledge_mastery.db",
        enable_llm: bool = False,
    ) -> None:
        self.graph = KnowledgeGraph()
        self.graph.load_directory(graph_dir)
        self.storage = SQLiteBackend(db_path)
        self.observer = ObserverPipeline(self.graph, enable_llm=enable_llm)

    def _get_or_create_profile(self, user_id: str) -> UserProfile:
        profile = self.storage.load_profile(user_id)
        if profile is None:
            profile = UserProfile(user_id=user_id)
        return profile

    def _apply_events(
        self, profile: UserProfile, events: list[ObservationEvent]
    ) -> None:
        """Apply observation events to a profile (update mastery + propagate)."""
        for event in events:
            self.storage.append_observation(event)
            for node_id in event.node_ids:
                entry = profile.get_mastery(node_id)
                # Never overwrite user_edit entries via observation
                if entry.source == "user_edit":
                    continue
                updated = update_mastery(entry, event)
                profile.mastery[node_id] = updated
                propagate(self.graph, profile, node_id)

    # ── Observation ──────────────────────────────────────────────

    def observe(
        self,
        user_id: str,
        text: str,
        role: str = "user",
    ) -> list[ObservationEvent]:
        """Process a conversation turn. Returns extracted signals."""
        events = self.observer.observe(user_id, text, role)
        if not events:
            return []

        profile = self._get_or_create_profile(user_id)
        self._apply_events(profile, events)
        self.storage.save_profile(profile)
        return events

    # ── Query ────────────────────────────────────────────────────

    def get_mastery(self, user_id: str, node_id: str) -> MasteryEntry:
        """Get mastery for a single concept."""
        profile = self._get_or_create_profile(user_id)
        return profile.get_mastery(node_id)

    def get_profile(self, user_id: str) -> UserProfile:
        """Get full user profile."""
        return self._get_or_create_profile(user_id)

    def decide_explanation(
        self, user_id: str, node_id: str
    ) -> ExplanationPlan:
        """Get explanation strategy for a concept."""
        profile = self._get_or_create_profile(user_id)
        return decide(self.graph, profile, node_id)

    def decide_explanation_batch(
        self, user_id: str, node_ids: list[str]
    ) -> list[ExplanationPlan]:
        """Batch version for explaining multiple concepts."""
        profile = self._get_or_create_profile(user_id)
        return [decide(self.graph, profile, nid) for nid in node_ids]

    # ── Cold Start ───────────────────────────────────────────────

    def get_cold_start_questions(
        self, user_id: str, max_questions: int = 5
    ) -> list[ColdStartQuestion]:
        """Get profiling questions for a new/sparse user."""
        profile = self._get_or_create_profile(user_id)
        return select_questions(self.graph, profile, max_questions)

    def submit_cold_start_answer(
        self, user_id: str, node_id: str, knows: bool
    ) -> None:
        """Process a cold start answer."""
        event = ObservationEvent(
            user_id=user_id,
            node_ids=[node_id],
            signal_strength=SignalStrength.MEDIUM,
            signal_direction=SignalDirection.KNOWS if knows else SignalDirection.DOESNT_KNOW,
            evidence_type="cold_start",
            raw_excerpt=f"Cold start: user {'knows' if knows else 'does not know'} {node_id}",
            confidence_modifier=0.8,
        )
        profile = self._get_or_create_profile(user_id)
        self.storage.append_observation(event)

        entry = profile.get_mastery(node_id)
        updated = update_mastery(entry, event)
        profile.mastery[node_id] = MasteryEntry(
            score=updated.score,
            confidence=updated.confidence,
            last_updated=updated.last_updated,
            observation_count=updated.observation_count,
            source="cold_start",
        )
        propagate(self.graph, profile, node_id)
        self.storage.save_profile(profile)

    # ── Analyzers (Git + Project scanning) ───────────────────────

    def analyze_git(
        self, user_id: str, repo_path: str, max_commits: int = 200
    ) -> list[ObservationEvent]:
        """Analyze git history to infer user knowledge."""
        from knowledge_mastery.analyzers.git_analyzer import GitAnalyzer

        analyzer = GitAnalyzer(self.graph)
        events = analyzer.analyze(repo_path, user_id, max_commits)
        if events:
            profile = self._get_or_create_profile(user_id)
            self._apply_events(profile, events)
            self.storage.save_profile(profile)
        return events

    def analyze_project(
        self, user_id: str, project_path: str
    ) -> list[ObservationEvent]:
        """Scan project files to infer tech stack knowledge."""
        from knowledge_mastery.analyzers.project_analyzer import ProjectAnalyzer

        analyzer = ProjectAnalyzer(self.graph)
        events = analyzer.analyze(project_path, user_id)
        if events:
            profile = self._get_or_create_profile(user_id)
            self._apply_events(profile, events)
            self.storage.save_profile(profile)
        return events

    # ── User Self-Edit ───────────────────────────────────────────

    def set_mastery(
        self, user_id: str, node_id: str, score: float
    ) -> MasteryEntry:
        """User manually sets mastery level. Highest priority — never overwritten."""
        from knowledge_mastery.editor import ProfileEditor
        editor = ProfileEditor(self)
        return editor.set_mastery(user_id, node_id, score)

    def remove_mastery(self, user_id: str, node_id: str) -> bool:
        """User removes a mastery entry (resets to unknown)."""
        from knowledge_mastery.editor import ProfileEditor
        editor = ProfileEditor(self)
        return editor.remove_mastery(user_id, node_id)

    def bulk_edit(
        self, user_id: str, edits: dict[str, float]
    ) -> dict[str, MasteryEntry]:
        """User sets multiple mastery levels at once."""
        from knowledge_mastery.editor import ProfileEditor
        editor = ProfileEditor(self)
        return editor.bulk_edit(user_id, edits)

    def export_editable(self, user_id: str) -> str:
        """Export profile as editable YAML."""
        from knowledge_mastery.editor import ProfileEditor
        editor = ProfileEditor(self)
        return editor.export_editable(user_id)

    def import_edited(self, user_id: str, yaml_text: str) -> UserProfile:
        """Import a user-edited YAML profile."""
        from knowledge_mastery.editor import ProfileEditor
        editor = ProfileEditor(self)
        return editor.import_edited(user_id, yaml_text)

    # ── Export ───────────────────────────────────────────────────

    def export_profile(self, user_id: str, token_budget: int = 4096) -> str:
        """Export profile as compact text for system prompt injection."""
        profile = self._get_or_create_profile(user_id)
        return _export_profile(profile, self.graph, token_budget)

    def save_profile_md(
        self,
        user_id: str,
        output_dir: str | Path,
        filename: str | None = None,
    ) -> Path:
        """Save profile as a Markdown file to the specified directory.

        The Markdown file is human-readable and editable. Users can modify
        scores directly, then use load_profile_md to re-import changes.
        """
        profile = self._get_or_create_profile(user_id)
        return save_markdown_file(profile, self.graph, output_dir, filename)

    def load_profile_md(self, file_path: str | Path) -> UserProfile:
        """Load and apply a user-edited Markdown profile.

        Reads the Markdown file, extracts mastery scores and tags,
        then applies them as user_edit entries (highest priority).
        """
        data = load_markdown_file(file_path)
        user_id = data.get("user_id")
        if not user_id:
            raise ValueError("Markdown file missing user_id in frontmatter")

        profile = self._get_or_create_profile(user_id)
        now = datetime.now()
        edited_nodes: list[str] = []

        for node_id, score in data["mastery"].items():
            if node_id not in self.graph.nodes:
                continue
            entry = MasteryEntry(
                score=score,
                confidence=1.0,
                last_updated=now,
                observation_count=0,
                source="user_edit",
            )
            profile.mastery[node_id] = entry
            edited_nodes.append(node_id)

        if data.get("tags"):
            profile.tags = data["tags"]

        for node_id in edited_nodes:
            propagate(self.graph, profile, node_id)

        self.storage.save_profile(profile)
        return profile

    # ── Claude Code Memory ────────────────────────────────────

    def sync_to_claude_memory(
        self,
        user_id: str,
        project_dir: str | Path | None = None,
    ) -> Path:
        """Sync user profile into Claude Code's memory system.

        Writes the knowledge profile as a Claude Code memory file so that
        Claude automatically adapts explanation depth in future conversations.

        Args:
            user_id: The user identifier.
            project_dir: Scope to a project directory. None = home scope.

        Returns:
            Path to the written memory file.
        """
        profile = self._get_or_create_profile(user_id)
        return sync_to_claude_memory(profile, self.graph, project_dir)

    # ── Search ──────────────────────────────────────────────────

    def search_nodes(self, query: str, limit: int = 10) -> list[dict]:
        """Search knowledge graph nodes."""
        query_lower = query.lower()
        results = []
        for node_id, node in self.graph.nodes.items():
            if query_lower in node.name.lower() or any(
                query_lower in a.lower() for a in node.aliases
            ):
                results.append({
                    "id": node.id,
                    "name": node.name,
                    "domain": node.domain_id,
                    "level": node.level,
                })
                if len(results) >= limit:
                    break
        return results
