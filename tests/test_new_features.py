"""Tests for new features: detectors, analyzers, editor, context."""

from pathlib import Path

import pytest

from knowledge_mastery.engine import KnowledgeMasteryEngine
from knowledge_mastery.observer.context import ConversationContext


@pytest.fixture
def engine(tmp_path):
    graphs_dir = Path(__file__).parent.parent / "graphs"
    db_path = tmp_path / "test.db"
    return KnowledgeMasteryEngine(graph_dir=graphs_dir, db_path=db_path)


# ── Context Manager ──────────────────────────────────────────

class TestConversationContext:
    def test_add_and_get(self):
        ctx = ConversationContext()
        ctx.add_turn("u1", "hello", "user")
        ctx.add_turn("u1", "hi there", "assistant")
        turns = ctx.get_context("u1")
        assert len(turns) == 2
        assert turns[0]["role"] == "user"
        assert turns[1]["role"] == "assistant"

    def test_separate_users(self):
        ctx = ConversationContext()
        ctx.add_turn("u1", "a", "user")
        ctx.add_turn("u2", "b", "user")
        assert len(ctx.get_context("u1")) == 1
        assert len(ctx.get_context("u2")) == 1

    def test_context_text(self):
        ctx = ConversationContext()
        ctx.add_turn("u1", "hello", "user")
        ctx.add_turn("u1", "hi", "assistant")
        text = ctx.get_context_text("u1")
        assert "hello" in text
        assert "hi" in text

    def test_clear(self):
        ctx = ConversationContext()
        ctx.add_turn("u1", "hello", "user")
        ctx.clear("u1")
        assert len(ctx.get_context("u1")) == 0


# ── Correction Detector ──────────────────────────────────────

class TestCorrectionDetector:
    def test_correction_detected(self, engine):
        # Simulate AI saying something
        engine.observe("u1", "Attention uses RNN internally", role="assistant")
        # User corrects
        events = engine.observe("u1", "No, that's wrong. Attention doesn't use RNN, it uses query key value dot products")
        correction_events = [e for e in events if e.evidence_type == "user_corrects_ai"]
        assert len(correction_events) > 0

    def test_no_false_correction(self, engine):
        events = engine.observe("u1", "I agree, that sounds right about transformers")
        correction_events = [e for e in events if e.evidence_type == "user_corrects_ai"]
        assert len(correction_events) == 0


# ── Confusion Detector ───────────────────────────────────────

class TestConfusionDetector:
    def test_confusion_with_topic(self, engine):
        # First provide context with a topic
        engine.observe("u1", "Let me explain attention mechanism", role="assistant")
        events = engine.observe("u1", "I don't get it, can you explain attention again?")
        confusion_events = [e for e in events if e.evidence_type == "user_confused"]
        assert len(confusion_events) > 0

    def test_chinese_confusion(self, engine):
        engine.observe("u1", "Attention works like this...", role="assistant")
        events = engine.observe("u1", "还是不明白 attention 是怎么工作的")
        has_confusion = any(e.evidence_type == "user_confused" for e in events)
        assert has_confusion


# ── Code Writing Detector ────────────────────────────────────

class TestCodeWritingDetector:
    def test_pytorch_import(self, engine):
        events = engine.observe("u1", "```python\nimport torch\nimport torch.nn as nn\nmodel = nn.Transformer()\n```")
        code_events = [e for e in events if e.evidence_type == "code_writing"]
        assert len(code_events) > 0
        all_nodes = [nid for e in code_events for nid in e.node_ids]
        assert "ml.pytorch" in all_nodes

    def test_sklearn_import(self, engine):
        events = engine.observe("u1", "```python\nfrom sklearn.ensemble import RandomForestClassifier\nclf = RandomForestClassifier()\n```")
        code_events = [e for e in events if e.evidence_type == "code_writing"]
        assert len(code_events) > 0


# ── User Self-Edit ───────────────────────────────────────────

class TestUserEdit:
    def test_set_mastery(self, engine):
        entry = engine.set_mastery("u1", "ml.python", 0.95)
        assert entry.score == 0.95
        assert entry.source == "user_edit"
        assert entry.confidence == 1.0

    def test_user_edit_not_overwritten_by_observation(self, engine):
        engine.set_mastery("u1", "ml.python", 0.95)
        # Observation should NOT overwrite user_edit
        engine.observe("u1", "What is Python?")
        entry = engine.get_mastery("u1", "ml.python")
        assert entry.score == 0.95
        assert entry.source == "user_edit"

    def test_remove_mastery(self, engine):
        engine.set_mastery("u1", "ml.python", 0.9)
        assert engine.remove_mastery("u1", "ml.python")
        entry = engine.get_mastery("u1", "ml.python")
        assert entry.source == "default"

    def test_bulk_edit(self, engine):
        results = engine.bulk_edit("u1", {
            "ml.python": 0.9,
            "ml.pytorch": 0.7,
        })
        assert results["ml.python"].score == 0.9
        assert results["ml.pytorch"].score == 0.7

    def test_export_import_roundtrip(self, engine):
        engine.set_mastery("u1", "ml.python", 0.9)
        engine.set_mastery("u1", "ml.transformer", 0.3)

        yaml_text = engine.export_editable("u1")
        assert "ml.python" in yaml_text
        assert "0.9" in yaml_text

        # Import to new user
        profile = engine.import_edited("u2", yaml_text)
        assert profile.mastery["ml.python"].score == 0.9
        assert profile.mastery["ml.python"].source == "user_edit"

    def test_invalid_score(self, engine):
        with pytest.raises(ValueError):
            engine.set_mastery("u1", "ml.python", 1.5)


# ── Multi-turn Context ───────────────────────────────────────

class TestMultiTurnContext:
    def test_ai_response_recorded(self, engine):
        engine.observe("u1", "Tell me about transformers")
        engine.observe("u1", "Transformers use self-attention", role="assistant")
        ctx = engine.observer.context.get_context("u1")
        assert len(ctx) == 2

    def test_context_helps_correction(self, engine):
        engine.observe("u1", "How does attention work?", role="user")
        engine.observe("u1", "Attention uses RNN internally", role="assistant")
        events = engine.observe("u1", "No that's wrong, attention uses dot product of queries and keys")
        all_types = [e.evidence_type for e in events]
        assert "user_corrects_ai" in all_types


# ── Git Analyzer ─────────────────────────────────────────────

class TestGitAnalyzer:
    def test_non_git_repo(self, engine, tmp_path):
        events = engine.analyze_git("u1", str(tmp_path))
        assert isinstance(events, list)


# ── Project Analyzer ─────────────────────────────────────────

class TestProjectAnalyzer:
    def test_scan_empty_dir(self, engine, tmp_path):
        events = engine.analyze_project("u1", str(tmp_path))
        assert isinstance(events, list)

    def test_scan_with_requirements(self, engine, tmp_path):
        req_file = tmp_path / "requirements.txt"
        req_file.write_text("torch>=2.0\nnumpy\nscikit-learn\n")
        events = engine.analyze_project("u1", str(tmp_path))
        assert isinstance(events, list)
        if events:
            all_nodes = [nid for e in events for nid in e.node_ids]
            assert any("ml." in n for n in all_nodes)
