"""Tests for knowledge graph propagation."""

from pathlib import Path

import pytest

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.profile import MasteryEntry, UserProfile
from knowledge_mastery.scoring.propagation import (
    propagate_downward,
    propagate_upward,
)


@pytest.fixture
def graph():
    g = KnowledgeGraph()
    graphs_dir = Path(__file__).parent.parent / "graphs"
    g.load_directory(graphs_dir)
    return g


@pytest.fixture
def profile():
    return UserProfile(user_id="test")


class TestDownwardPropagation:
    def test_knowing_transformer_implies_attention(self, graph, profile):
        """If user knows Transformer, should infer knowledge of Attention."""
        profile.mastery["ml.transformer"] = MasteryEntry(
            score=0.9, confidence=0.8, source="observed"
        )
        propagate_downward(graph, profile, "ml.transformer")
        assert "ml.attention" in profile.mastery
        assert profile.mastery["ml.attention"].score > 0.5
        assert profile.mastery["ml.attention"].source == "propagated"

    def test_propagation_halves_confidence(self, graph, profile):
        """Propagated confidence should be less than original."""
        profile.mastery["ml.transformer"] = MasteryEntry(
            score=0.9, confidence=0.8, source="observed"
        )
        propagate_downward(graph, profile, "ml.transformer")
        assert profile.mastery["ml.attention"].confidence < 0.8

    def test_never_overwrites_observed(self, graph, profile):
        """Propagation must never overwrite direct observations."""
        profile.mastery["ml.attention"] = MasteryEntry(
            score=0.3, confidence=0.9, source="observed"
        )
        profile.mastery["ml.transformer"] = MasteryEntry(
            score=0.9, confidence=0.8, source="observed"
        )
        propagate_downward(graph, profile, "ml.transformer")
        # Attention should stay at 0.3 (observed), not be overwritten
        assert profile.mastery["ml.attention"].score == 0.3
        assert profile.mastery["ml.attention"].source == "observed"


class TestUpwardPropagation:
    def test_not_knowing_attention_blocks_transformer(self, graph, profile):
        """If user doesn't know Attention, Transformer should be blocked."""
        profile.mastery["ml.attention"] = MasteryEntry(
            score=0.1, confidence=0.8, source="observed"
        )
        propagate_upward(graph, profile, "ml.attention")
        assert "ml.transformer" in profile.mastery
        assert profile.mastery["ml.transformer"].score < 0.5

    def test_never_overwrites_observed_upward(self, graph, profile):
        """Upward propagation must never overwrite direct observations."""
        profile.mastery["ml.transformer"] = MasteryEntry(
            score=0.9, confidence=0.9, source="observed"
        )
        profile.mastery["ml.attention"] = MasteryEntry(
            score=0.1, confidence=0.8, source="observed"
        )
        propagate_upward(graph, profile, "ml.attention")
        # Transformer should stay observed
        assert profile.mastery["ml.transformer"].score == 0.9
        assert profile.mastery["ml.transformer"].source == "observed"
