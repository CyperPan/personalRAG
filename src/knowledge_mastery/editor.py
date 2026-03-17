"""User self-edit interface for viewing and editing knowledge profiles."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

import yaml

from knowledge_mastery.models.profile import MasteryEntry, UserProfile
from knowledge_mastery.scoring.propagation import propagate

if TYPE_CHECKING:
    from knowledge_mastery.engine import KnowledgeMasteryEngine

logger = logging.getLogger(__name__)


class ProfileEditor:
    """Allows users to directly view and edit their knowledge profile.

    Entries created via user_edit have the highest priority and are NEVER
    overwritten by observation or propagation. The user knows themselves best.
    """

    def __init__(self, engine: KnowledgeMasteryEngine) -> None:
        self.engine = engine

    def set_mastery(
        self,
        user_id: str,
        node_id: str,
        score: float,
    ) -> MasteryEntry:
        """User manually sets their mastery level for a concept.

        Args:
            user_id: The user identifier.
            node_id: The knowledge graph node ID.
            score: Mastery score between 0.0 and 1.0.

        Returns:
            The created MasteryEntry.

        Raises:
            ValueError: If score is not in [0, 1] or node_id is unknown.
        """
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"Score must be between 0 and 1, got {score}")

        if node_id not in self.engine.graph.nodes:
            raise ValueError(f"Unknown node_id: {node_id}")

        entry = MasteryEntry(
            score=score,
            confidence=1.0,  # User is authoritative
            last_updated=datetime.now(),
            observation_count=0,
            source="user_edit",
        )

        profile = self.engine._get_or_create_profile(user_id)
        profile.mastery[node_id] = entry

        # Run propagation from this node
        propagate(self.engine.graph, profile, node_id)

        self.engine.storage.save_profile(profile)
        return entry

    def remove_mastery(self, user_id: str, node_id: str) -> bool:
        """User removes a mastery entry (resets to unknown).

        Args:
            user_id: The user identifier.
            node_id: The knowledge graph node ID to remove.

        Returns:
            True if the entry was removed, False if it did not exist.
        """
        profile = self.engine._get_or_create_profile(user_id)

        if node_id not in profile.mastery:
            return False

        del profile.mastery[node_id]
        self.engine.storage.save_profile(profile)
        return True

    def bulk_edit(
        self,
        user_id: str,
        edits: dict[str, float],
    ) -> dict[str, MasteryEntry]:
        """User sets multiple mastery levels at once.

        Args:
            user_id: The user identifier.
            edits: Mapping of node_id to desired score (0.0-1.0).

        Returns:
            Mapping of node_id to the created MasteryEntry.

        Raises:
            ValueError: If any score is not in [0, 1] or any node_id is unknown.
        """
        # Validate all inputs first
        for node_id, score in edits.items():
            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Score must be between 0 and 1 for {node_id}, got {score}"
                )
            if node_id not in self.engine.graph.nodes:
                raise ValueError(f"Unknown node_id: {node_id}")

        profile = self.engine._get_or_create_profile(user_id)
        results: dict[str, MasteryEntry] = {}
        now = datetime.now()

        for node_id, score in edits.items():
            entry = MasteryEntry(
                score=score,
                confidence=1.0,
                last_updated=now,
                observation_count=0,
                source="user_edit",
            )
            profile.mastery[node_id] = entry
            results[node_id] = entry

        # Run propagation for each edited node
        for node_id in edits:
            propagate(self.engine.graph, profile, node_id)

        self.engine.storage.save_profile(profile)
        return results

    def set_tags(self, user_id: str, tags: list[str]) -> None:
        """User sets their own archetype tags.

        Args:
            user_id: The user identifier.
            tags: List of tag strings (e.g., ["ml-engineer", "python-expert"]).
        """
        profile = self.engine._get_or_create_profile(user_id)
        profile.tags = list(tags)
        self.engine.storage.save_profile(profile)

    def export_editable(self, user_id: str) -> str:
        """Export profile as YAML that user can edit and re-import.

        Format:
            mastery:
              ml.python:
                score: 0.9
                name: Python Programming
              ml.transformer:
                score: 0.3
                name: Transformer Architecture
            tags:
              - ml-engineer
              - python-expert

        Args:
            user_id: The user identifier.

        Returns:
            YAML string representation of the profile.
        """
        profile = self.engine._get_or_create_profile(user_id)

        mastery_dict: dict[str, dict] = {}
        for node_id, entry in sorted(profile.mastery.items()):
            node = self.engine.graph.nodes.get(node_id)
            name = node.name if node else node_id
            mastery_dict[node_id] = {
                "score": round(entry.score, 3),
                "name": name,
            }

        export_data: dict = {
            "mastery": mastery_dict,
            "tags": profile.tags,
        }

        return yaml.dump(
            export_data,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
        )

    def import_edited(self, user_id: str, yaml_text: str) -> UserProfile:
        """Import a user-edited YAML profile.

        Parses the YAML, validates scores, creates MasteryEntry objects with
        source="user_edit" and confidence=1.0, runs propagation, and saves.

        Args:
            user_id: The user identifier.
            yaml_text: YAML string in the format produced by export_editable.

        Returns:
            The updated UserProfile.

        Raises:
            ValueError: If YAML is malformed or scores are out of range.
        """
        try:
            data = yaml.safe_load(yaml_text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError("YAML root must be a mapping")

        profile = self.engine._get_or_create_profile(user_id)
        now = datetime.now()

        # Process mastery entries
        mastery_data = data.get("mastery", {})
        if not isinstance(mastery_data, dict):
            raise ValueError("'mastery' must be a mapping")

        edited_nodes: list[str] = []

        for node_id, node_data in mastery_data.items():
            if not isinstance(node_data, dict):
                raise ValueError(
                    f"Entry for {node_id} must be a mapping with a 'score' key"
                )

            score = node_data.get("score")
            if score is None:
                raise ValueError(f"Missing 'score' for node {node_id}")

            try:
                score = float(score)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid score for {node_id}: {score}"
                ) from exc

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Score must be between 0 and 1 for {node_id}, got {score}"
                )

            # Skip unknown nodes with a warning rather than failing
            if node_id not in self.engine.graph.nodes:
                logger.warning(
                    "Skipping unknown node_id during import: %s", node_id
                )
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

        # Process tags
        tags_data = data.get("tags", [])
        if isinstance(tags_data, list):
            profile.tags = [str(t) for t in tags_data]

        # Run propagation for each edited node
        for node_id in edited_nodes:
            propagate(self.engine.graph, profile, node_id)

        self.engine.storage.save_profile(profile)
        return profile
