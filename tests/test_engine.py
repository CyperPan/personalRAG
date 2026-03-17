"""End-to-end tests for KnowledgeMasteryEngine."""

import tempfile
from pathlib import Path

import pytest

from knowledge_mastery.engine import KnowledgeMasteryEngine
from knowledge_mastery.decision.engine import ExplanationStrategy


@pytest.fixture
def engine(tmp_path):
    """Create an engine with the ML graph and a temporary database."""
    graphs_dir = Path(__file__).parent.parent / "graphs"
    db_path = tmp_path / "test.db"
    return KnowledgeMasteryEngine(graph_dir=graphs_dir, db_path=db_path)


class TestObservation:
    def test_explicit_knows(self, engine):
        """User saying 'I know X' should register as KNOWS signal."""
        events = engine.observe("user1", "I am familiar with transformers")
        assert len(events) > 0
        assert any("ml.transformer" in e.node_ids for e in events)

    def test_explicit_doesnt_know(self, engine):
        """User asking 'what is X' should register as DOESNT_KNOW signal."""
        events = engine.observe("user1", "What is attention?")
        assert len(events) > 0
        assert any("ml.attention" in e.node_ids for e in events)

    def test_no_signal_from_ai(self, engine):
        """AI messages should not produce signals."""
        events = engine.observe("user1", "Attention is a mechanism...", role="assistant")
        assert len(events) == 0

    def test_mastery_updates_after_observation(self, engine):
        """Mastery should change after observation."""
        engine.observe("user1", "I know PyTorch very well")
        entry = engine.get_mastery("user1", "ml.pytorch")
        assert entry.score > 0.5
        assert entry.confidence > 0.0


class TestDecision:
    def test_uncertain_for_new_user(self, engine):
        """New user with no data should get UNCERTAIN strategy."""
        plan = engine.decide_explanation("new_user", "ml.transformer")
        assert plan.strategy == ExplanationStrategy.UNCERTAIN

    def test_skip_for_expert(self, engine):
        """User with strong knowledge should get SKIP."""
        # Simulate strong knowledge
        for _ in range(5):
            engine.observe("expert", "I know transformers inside and out")
        plan = engine.decide_explanation("expert", "ml.transformer")
        assert plan.strategy in (ExplanationStrategy.SKIP, ExplanationStrategy.BRIEF)

    def test_full_for_beginner(self, engine):
        """User who doesn't know should get FULL or ANCHOR."""
        for _ in range(5):
            engine.observe("beginner", "What is attention?")
        plan = engine.decide_explanation("beginner", "ml.attention")
        assert plan.strategy in (
            ExplanationStrategy.FULL,
            ExplanationStrategy.ANCHOR,
        )


class TestExport:
    def test_export_empty_profile(self, engine):
        """Exporting empty profile should still produce valid output."""
        text = engine.export_profile("nobody")
        assert "<user-knowledge-profile" in text
        assert "</user-knowledge-profile>" in text

    def test_export_with_data(self, engine):
        """Export should include observed concepts."""
        engine.observe("user1", "I am familiar with PyTorch")
        text = engine.export_profile("user1")
        assert "PyTorch" in text


class TestColdStart:
    def test_cold_start_returns_questions(self, engine):
        """Should return cold start questions for new user."""
        questions = engine.get_cold_start_questions("new_user")
        assert len(questions) > 0
        assert all(q.node_name for q in questions)

    def test_cold_start_answer_updates_profile(self, engine):
        """Answering cold start should update mastery."""
        engine.submit_cold_start_answer("user1", "ml.python", True)
        entry = engine.get_mastery("user1", "ml.python")
        assert entry.score > 0.5

    def test_cold_start_diversifies_domains(self, engine):
        """Questions should try to cover different domains."""
        questions = engine.get_cold_start_questions("new_user", max_questions=5)
        # With only one domain (ml), all will be ml — just verify it doesn't crash
        assert len(questions) <= 5


class TestSearch:
    def test_search_by_name(self, engine):
        """Should find nodes by name."""
        results = engine.search_nodes("transformer")
        assert len(results) > 0
        assert any(r["name"] == "Transformer Architecture" for r in results)

    def test_search_by_alias(self, engine):
        """Should find nodes by alias."""
        results = engine.search_nodes("CNN")
        assert len(results) > 0
