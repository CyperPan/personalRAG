from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class MasteryEntry:
    score: float  # 0.0 - 1.0
    confidence: float  # 0.0 - 1.0
    last_updated: datetime = field(default_factory=datetime.now)
    observation_count: int = 0
    source: str = "observed"  # "observed" | "propagated" | "predicted" | "cold_start"


@dataclass
class UserProfile:
    user_id: str
    created_at: datetime = field(default_factory=datetime.now)
    mastery: dict[str, MasteryEntry] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    version: int = 0

    # Default for unknown nodes
    DEFAULT_SCORE = 0.5
    DEFAULT_CONFIDENCE = 0.0

    def get_mastery(self, node_id: str) -> MasteryEntry:
        """Get mastery entry, returning default for unknown nodes."""
        if node_id in self.mastery:
            return self.mastery[node_id]
        return MasteryEntry(
            score=self.DEFAULT_SCORE,
            confidence=self.DEFAULT_CONFIDENCE,
            source="default",
        )
