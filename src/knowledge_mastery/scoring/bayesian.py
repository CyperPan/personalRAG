"""Bayesian mastery scoring with Beta distribution model."""

from __future__ import annotations

import math
from datetime import datetime

from knowledge_mastery.models.events import (
    SIGNAL_WEIGHT,
    ObservationEvent,
    SignalDirection,
)
from knowledge_mastery.models.profile import MasteryEntry

# Max pseudo-observation count (saturation point)
MAX_N = 20.0

# Confidence half-life in days (reflects forgetting)
HALF_LIFE_DAYS = 90.0


def update_mastery(entry: MasteryEntry, event: ObservationEvent) -> MasteryEntry:
    """Update a mastery entry given a new observation event.

    Uses Beta distribution: Beta(alpha, beta) where
    - alpha = evidence for "knows"
    - beta = evidence for "doesn't know"
    - score = alpha / (alpha + beta)  (posterior mean)
    - confidence = (alpha + beta - 2) / MAX_N  (observation density)
    """
    w = SIGNAL_WEIGHT[event.signal_strength] * event.confidence_modifier

    # Convert current score + confidence back to pseudo-counts
    n = entry.confidence * MAX_N
    alpha = entry.score * n + 1.0  # +1 for Beta prior
    beta_ = (1.0 - entry.score) * n + 1.0

    if event.signal_direction == SignalDirection.KNOWS:
        alpha += w
    else:
        beta_ += w

    new_score = alpha / (alpha + beta_)
    new_n = alpha + beta_ - 2.0  # subtract the 2 from priors
    new_confidence = min(new_n / MAX_N, 1.0)

    return MasteryEntry(
        score=new_score,
        confidence=new_confidence,
        last_updated=event.timestamp,
        observation_count=entry.observation_count + 1,
        source="observed",
    )


def decay_confidence(entry: MasteryEntry, now: datetime | None = None) -> MasteryEntry:
    """Apply time-based confidence decay (exponential, 90-day half-life)."""
    if now is None:
        now = datetime.now()

    days_elapsed = (now - entry.last_updated).total_seconds() / 86400.0
    if days_elapsed <= 0:
        return entry

    decay_factor = math.exp(-days_elapsed * math.log(2) / HALF_LIFE_DAYS)
    return MasteryEntry(
        score=entry.score,
        confidence=entry.confidence * decay_factor,
        last_updated=entry.last_updated,
        observation_count=entry.observation_count,
        source=entry.source,
    )
