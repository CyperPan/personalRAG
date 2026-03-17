"""Tests for Bayesian mastery scoring."""

import pytest
from datetime import datetime, timedelta

from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)
from knowledge_mastery.models.profile import MasteryEntry
from knowledge_mastery.scoring.bayesian import (
    decay_confidence,
    update_mastery,
)


def _make_event(
    direction: SignalDirection = SignalDirection.KNOWS,
    strength: SignalStrength = SignalStrength.STRONG,
    confidence_modifier: float = 1.0,
) -> ObservationEvent:
    return ObservationEvent(
        user_id="test",
        node_ids=["test.node"],
        signal_strength=strength,
        signal_direction=direction,
        evidence_type="test",
        confidence_modifier=confidence_modifier,
    )


class TestBayesianUpdate:
    def test_score_stays_in_bounds(self):
        """Score must always be in [0, 1]."""
        entry = MasteryEntry(score=0.5, confidence=0.0)

        # Apply many KNOWS signals
        for _ in range(50):
            entry = update_mastery(entry, _make_event(SignalDirection.KNOWS))
        assert 0.0 <= entry.score <= 1.0
        assert 0.0 <= entry.confidence <= 1.0

        # Apply many DOESNT_KNOW signals
        entry = MasteryEntry(score=0.5, confidence=0.0)
        for _ in range(50):
            entry = update_mastery(entry, _make_event(SignalDirection.DOESNT_KNOW))
        assert 0.0 <= entry.score <= 1.0

    def test_knows_increases_score(self):
        """KNOWS signal should increase score."""
        entry = MasteryEntry(score=0.5, confidence=0.0)
        updated = update_mastery(entry, _make_event(SignalDirection.KNOWS))
        assert updated.score > entry.score

    def test_doesnt_know_decreases_score(self):
        """DOESNT_KNOW signal should decrease score."""
        entry = MasteryEntry(score=0.5, confidence=0.0)
        updated = update_mastery(entry, _make_event(SignalDirection.DOESNT_KNOW))
        assert updated.score < entry.score

    def test_confidence_increases_with_observations(self):
        """Confidence should grow with observations."""
        entry = MasteryEntry(score=0.5, confidence=0.0)
        updated = update_mastery(entry, _make_event())
        assert updated.confidence > entry.confidence

    def test_confidence_saturates(self):
        """Confidence should never exceed 1.0."""
        entry = MasteryEntry(score=0.5, confidence=0.0)
        for _ in range(100):
            entry = update_mastery(entry, _make_event())
        assert entry.confidence <= 1.0

    def test_strong_signal_has_more_impact(self):
        """STRONG signal should move score more than WEAK."""
        entry = MasteryEntry(score=0.5, confidence=0.0)
        strong = update_mastery(entry, _make_event(strength=SignalStrength.STRONG))
        weak = update_mastery(entry, _make_event(strength=SignalStrength.WEAK))
        assert strong.score > weak.score

    def test_observation_count_increments(self):
        """Observation count should increment."""
        entry = MasteryEntry(score=0.5, confidence=0.0, observation_count=0)
        updated = update_mastery(entry, _make_event())
        assert updated.observation_count == 1


class TestConfidenceDecay:
    def test_no_decay_for_zero_time(self):
        now = datetime.now()
        entry = MasteryEntry(score=0.8, confidence=0.9, last_updated=now)
        decayed = decay_confidence(entry, now)
        assert decayed.confidence == pytest.approx(0.9)

    def test_decay_after_90_days(self):
        """After 90 days (half-life), confidence should halve."""
        now = datetime.now()
        entry = MasteryEntry(
            score=0.8, confidence=1.0,
            last_updated=now - timedelta(days=90),
        )
        decayed = decay_confidence(entry, now)
        assert decayed.confidence == pytest.approx(0.5, abs=0.01)

    def test_score_unchanged_by_decay(self):
        """Decay only affects confidence, not score."""
        now = datetime.now()
        entry = MasteryEntry(
            score=0.8, confidence=1.0,
            last_updated=now - timedelta(days=90),
        )
        decayed = decay_confidence(entry, now)
        assert decayed.score == entry.score
