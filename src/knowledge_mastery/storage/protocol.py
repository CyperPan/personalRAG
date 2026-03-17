"""Storage backend protocol."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from knowledge_mastery.models.events import ObservationEvent
from knowledge_mastery.models.profile import UserProfile


class StorageBackend(Protocol):
    def load_profile(self, user_id: str) -> UserProfile | None: ...
    def save_profile(self, profile: UserProfile) -> None: ...
    def append_observation(self, event: ObservationEvent) -> None: ...
    def load_observations(
        self, user_id: str, since: datetime | None = None
    ) -> list[ObservationEvent]: ...
