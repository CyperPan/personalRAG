"""SQLite storage backend."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)
from knowledge_mastery.models.profile import MasteryEntry, UserProfile


class SQLiteBackend:
    def __init__(self, db_path: str | Path = "knowledge_mastery.db") -> None:
        self.db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    profile_json TEXT NOT NULL,
                    version INTEGER DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS observations (
                    event_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_json TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_obs_user_time
                ON observations (user_id, timestamp)
            """)

    def load_profile(self, user_id: str) -> UserProfile | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT profile_json FROM user_profiles WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return self._deserialize_profile(row[0])

    def save_profile(self, profile: UserProfile) -> None:
        profile.version += 1
        profile_json = self._serialize_profile(profile)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO user_profiles
                   (user_id, profile_json, version, updated_at) VALUES (?, ?, ?, ?)""",
                (profile.user_id, profile_json, profile.version, datetime.now().isoformat()),
            )

    def append_observation(self, event: ObservationEvent) -> None:
        event_json = json.dumps({
            "user_id": event.user_id,
            "node_ids": event.node_ids,
            "signal_strength": event.signal_strength.value,
            "signal_direction": event.signal_direction.value,
            "evidence_type": event.evidence_type,
            "raw_excerpt": event.raw_excerpt,
            "confidence_modifier": event.confidence_modifier,
        })
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO observations (event_id, user_id, timestamp, event_json) VALUES (?, ?, ?, ?)",
                (event.event_id, event.user_id, event.timestamp.isoformat(), event_json),
            )

    def load_observations(
        self, user_id: str, since: datetime | None = None
    ) -> list[ObservationEvent]:
        with sqlite3.connect(self.db_path) as conn:
            if since:
                rows = conn.execute(
                    "SELECT event_id, timestamp, event_json FROM observations WHERE user_id = ? AND timestamp >= ? ORDER BY timestamp",
                    (user_id, since.isoformat()),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT event_id, timestamp, event_json FROM observations WHERE user_id = ? ORDER BY timestamp",
                    (user_id,),
                ).fetchall()

        events = []
        for event_id, timestamp, event_json in rows:
            data = json.loads(event_json)
            events.append(ObservationEvent(
                event_id=event_id,
                user_id=data["user_id"],
                node_ids=data["node_ids"],
                signal_strength=SignalStrength(data["signal_strength"]),
                signal_direction=SignalDirection(data["signal_direction"]),
                evidence_type=data["evidence_type"],
                raw_excerpt=data.get("raw_excerpt", ""),
                confidence_modifier=data.get("confidence_modifier", 1.0),
                timestamp=datetime.fromisoformat(timestamp),
            ))
        return events

    def _serialize_profile(self, profile: UserProfile) -> str:
        mastery_data = {}
        for node_id, entry in profile.mastery.items():
            mastery_data[node_id] = {
                "score": entry.score,
                "confidence": entry.confidence,
                "last_updated": entry.last_updated.isoformat(),
                "observation_count": entry.observation_count,
                "source": entry.source,
            }
        return json.dumps({
            "user_id": profile.user_id,
            "created_at": profile.created_at.isoformat(),
            "mastery": mastery_data,
            "tags": profile.tags,
            "version": profile.version,
        })

    def _deserialize_profile(self, json_str: str) -> UserProfile:
        data = json.loads(json_str)
        mastery = {}
        for node_id, entry_data in data.get("mastery", {}).items():
            mastery[node_id] = MasteryEntry(
                score=entry_data["score"],
                confidence=entry_data["confidence"],
                last_updated=datetime.fromisoformat(entry_data["last_updated"]),
                observation_count=entry_data["observation_count"],
                source=entry_data["source"],
            )
        return UserProfile(
            user_id=data["user_id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            mastery=mastery,
            tags=data.get("tags", []),
            version=data.get("version", 0),
        )
