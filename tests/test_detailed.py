"""Detailed unit tests for editor, detectors, storage, decision engine, context, and export."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from knowledge_mastery.decision.engine import (
    ExplanationStrategy,
    decide,
    find_nearest_known,
)
from knowledge_mastery.editor import ProfileEditor
from knowledge_mastery.engine import KnowledgeMasteryEngine
from knowledge_mastery.export.compact import export_profile
from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)
from knowledge_mastery.models.profile import MasteryEntry, UserProfile
from knowledge_mastery.observer.context import ConversationContext
from knowledge_mastery.observer.detectors.code_detector import CodeWritingDetector
from knowledge_mastery.observer.detectors.confusion import ConfusionDetector
from knowledge_mastery.observer.detectors.correction import CorrectionDetector
from knowledge_mastery.observer.detectors.terminology import TerminologyDetector
from knowledge_mastery.storage.sqlite import SQLiteBackend


# ── Fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def engine(tmp_path):
    graphs_dir = Path(__file__).parent.parent / "graphs"
    db_path = tmp_path / "test.db"
    return KnowledgeMasteryEngine(graph_dir=graphs_dir, db_path=db_path)


@pytest.fixture
def editor(engine):
    return ProfileEditor(engine)


@pytest.fixture
def graph(engine):
    return engine.graph


@pytest.fixture
def storage(tmp_path):
    return SQLiteBackend(tmp_path / "storage_test.db")


# ── Editor edge cases ───────────────────────────────────────────────

class TestEditorImportEdited:
    def test_malformed_yaml_raises_value_error(self, editor):
        bad_yaml = "mastery:\n  - :\n  bad: [unterminated"
        with pytest.raises(ValueError, match="Invalid YAML"):
            editor.import_edited("user1", bad_yaml)

    def test_missing_score_field_raises(self, editor):
        yaml_text = yaml.dump({
            "mastery": {
                "ml.python": {"name": "Python Programming"}
            }
        })
        with pytest.raises(ValueError, match="Missing 'score'"):
            editor.import_edited("user1", yaml_text)

    def test_out_of_range_score_raises(self, editor):
        yaml_text = yaml.dump({
            "mastery": {
                "ml.python": {"score": 1.5, "name": "Python Programming"}
            }
        })
        with pytest.raises(ValueError, match="Score must be between 0 and 1"):
            editor.import_edited("user1", yaml_text)

    def test_negative_score_raises(self, editor):
        yaml_text = yaml.dump({
            "mastery": {
                "ml.python": {"score": -0.1, "name": "Python Programming"}
            }
        })
        with pytest.raises(ValueError, match="Score must be between 0 and 1"):
            editor.import_edited("user1", yaml_text)

    def test_unknown_node_id_skipped_with_warning(self, editor, caplog):
        yaml_text = yaml.dump({
            "mastery": {
                "ml.nonexistent_node_xyz": {"score": 0.5, "name": "Fake"},
                "ml.python": {"score": 0.8, "name": "Python Programming"},
            }
        })
        with caplog.at_level(logging.WARNING):
            profile = editor.import_edited("user1", yaml_text)

        # Should not crash; should skip the unknown node
        assert "ml.nonexistent_node_xyz" not in profile.mastery
        assert "ml.python" in profile.mastery
        assert profile.mastery["ml.python"].score == 0.8
        assert "Skipping unknown node_id" in caplog.text

    def test_valid_import_roundtrip(self, editor):
        yaml_text = yaml.dump({
            "mastery": {
                "ml.python": {"score": 0.9, "name": "Python Programming"},
                "ml.cnn": {"score": 0.4, "name": "CNN"},
            },
            "tags": ["ml-engineer"],
        })
        profile = editor.import_edited("user1", yaml_text)
        assert profile.mastery["ml.python"].score == 0.9
        assert profile.mastery["ml.python"].source == "user_edit"
        assert profile.mastery["ml.python"].confidence == 1.0
        assert "ml-engineer" in profile.tags


class TestEditorSetTags:
    def test_set_tags_persist(self, editor, engine):
        editor.set_tags("user_tags", ["data-scientist", "python-expert"])
        profile = engine.get_profile("user_tags")
        assert profile.tags == ["data-scientist", "python-expert"]

    def test_set_tags_overwrite(self, editor, engine):
        editor.set_tags("user_tags2", ["tag1"])
        editor.set_tags("user_tags2", ["tag2", "tag3"])
        profile = engine.get_profile("user_tags2")
        assert profile.tags == ["tag2", "tag3"]


class TestEditorBulkEdit:
    def test_bulk_edit_with_one_invalid_score_raises_before_changes(self, editor, engine):
        # First set a known good value
        editor.set_mastery("bulk_user", "ml.python", 0.5)

        with pytest.raises(ValueError, match="Score must be between 0 and 1"):
            editor.bulk_edit("bulk_user", {
                "ml.cnn": 0.8,
                "ml.rnn": 1.5,  # invalid
            })

        # The valid entry (ml.cnn) should NOT have been applied
        profile = engine.get_profile("bulk_user")
        assert "ml.cnn" not in profile.mastery or profile.mastery.get("ml.cnn", MasteryEntry(score=0.5, confidence=0.0)).source != "user_edit" or profile.mastery["ml.cnn"].score == 0.5
        # Original entry should still be intact
        assert profile.mastery["ml.python"].score == 0.5

    def test_bulk_edit_unknown_node_raises(self, editor):
        with pytest.raises(ValueError, match="Unknown node_id"):
            editor.bulk_edit("bulk_user2", {
                "ml.python": 0.8,
                "ml.fake_node": 0.5,
            })


class TestEditorExportEditable:
    def test_export_shows_correct_yaml_format(self, editor):
        editor.set_mastery("export_user", "ml.python", 0.9)
        editor.set_tags("export_user", ["ml-engineer"])

        yaml_text = editor.export_editable("export_user")
        data = yaml.safe_load(yaml_text)

        assert "mastery" in data
        assert "tags" in data
        assert "ml-engineer" in data["tags"]
        # ml.python should be present (may also have propagated entries)
        assert "ml.python" in data["mastery"]
        assert data["mastery"]["ml.python"]["score"] == 0.9
        assert data["mastery"]["ml.python"]["name"] == "Python Programming"


# ── Detector edge cases ─────────────────────────────────────────────

class TestCorrectionDetector:
    @pytest.fixture
    def detector(self):
        return CorrectionDetector()

    def test_chinese_pattern_budui(self, detector, graph):
        events = detector.detect("u1", "不对，transformer不是这样用的", "user", graph)
        assert len(events) >= 1
        assert events[0].signal_direction == SignalDirection.KNOWS

    def test_chinese_pattern_cuole(self, detector, graph):
        events = detector.detect("u1", "错了，attention机制是基于query key value的", "user", graph)
        assert len(events) >= 1

    def test_chinese_pattern_ni_gaocuole(self, detector, graph):
        events = detector.detect("u1", "你搞错了，backpropagation的chain rule不是这样的", "user", graph)
        assert len(events) >= 1

    def test_not_quite_pattern(self, detector, graph):
        events = detector.detect("u1", "Not quite. The transformer uses self-attention, not cross-attention here.", "user", graph)
        assert len(events) >= 1
        assert events[0].evidence_type == "user_corrects_ai"

    def test_no_match_returns_empty(self, detector, graph):
        events = detector.detect("u1", "Thanks for the explanation!", "user", graph)
        assert events == []

    def test_assistant_role_ignored(self, detector, graph):
        events = detector.detect("u1", "No, that's wrong about CNN", "assistant", graph)
        assert events == []


class TestConfusionDetector:
    @pytest.fixture
    def detector(self):
        return ConfusionDetector()

    def test_too_complex(self, detector, graph):
        events = detector.detect("u1", "This transformer explanation is too complex for me", "user", graph)
        assert len(events) >= 1
        assert events[0].signal_direction == SignalDirection.DOESNT_KNOW

    def test_im_confused(self, detector, graph):
        events = detector.detect("u1", "I'm confused about how attention works in transformers", "user", graph)
        assert len(events) >= 1

    def test_could_you_simplify(self, detector, graph):
        events = detector.detect("u1", "Could you simplify the explanation of backpropagation?", "user", graph)
        assert len(events) >= 1

    def test_no_matching_node_returns_empty(self, detector, graph):
        # Confusion about something not in the graph
        events = detector.detect("u1", "I'm confused about cooking pasta", "user", graph)
        assert events == []

    def test_assistant_role_ignored(self, detector, graph):
        events = detector.detect("u1", "I'm confused about CNN", "assistant", graph)
        assert events == []


class TestCodeWritingDetector:
    @pytest.fixture
    def detector(self):
        return CodeWritingDetector()

    def test_detect_conv2d(self, detector, graph):
        text = "```python\nimport torch\nconv = nn.Conv2d(3, 64, 3)\n```"
        events = detector.detect("u1", text, "user", graph)
        node_ids = [nid for e in events for nid in e.node_ids]
        assert "ml.cnn" in node_ids

    def test_detect_lstm(self, detector, graph):
        text = "```python\nlstm = nn.LSTM(input_size=10, hidden_size=20)\n```"
        events = detector.detect("u1", text, "user", graph)
        node_ids = [nid for e in events for nid in e.node_ids]
        assert "ml.rnn" in node_ids

    def test_detect_distributed_training(self, detector, graph):
        text = "```python\nfrom torch.distributed import init_process_group\n```"
        events = detector.detect("u1", text, "user", graph)
        node_ids = [nid for e in events for nid in e.node_ids]
        assert "ml.distributed_training" in node_ids

    def test_indented_code_blocks(self, detector, graph):
        text = "Here is my code:\n\n    import torch\n    model = nn.Conv2d(3, 64, 3)\n"
        events = detector.detect("u1", text, "user", graph)
        node_ids = [nid for e in events for nid in e.node_ids]
        assert "ml.cnn" in node_ids or "ml.pytorch" in node_ids

    def test_no_code_returns_empty(self, detector, graph):
        text = "I think transformers are really interesting models."
        events = detector.detect("u1", text, "user", graph)
        assert events == []

    def test_assistant_role_ignored(self, detector, graph):
        text = "```python\nimport torch\n```"
        events = detector.detect("u1", text, "assistant", graph)
        assert events == []


class TestTerminologyDetector:
    @pytest.fixture
    def detector(self):
        return TerminologyDetector()

    def test_short_text_returns_empty(self, detector, graph):
        events = detector.detect("u1", "CNN is cool", "user", graph)
        assert events == []  # < 20 chars

    def test_question_mark_returns_empty(self, detector, graph):
        events = detector.detect("u1", "What is a convolutional neural network and how does it work?", "user", graph)
        assert events == []

    def test_chinese_question_mark_returns_empty(self, detector, graph):
        events = detector.detect("u1", "transformer的attention机制是怎么工作的？", "user", graph)
        assert events == []

    def test_valid_terminology_detected(self, detector, graph):
        text = "I implemented a convolutional neural network for image classification yesterday."
        events = detector.detect("u1", text, "user", graph)
        assert len(events) >= 1
        assert events[0].evidence_type == "uses_terminology"
        assert events[0].signal_direction == SignalDirection.KNOWS


# ── SQLite storage ──────────────────────────────────────────────────

class TestSQLiteStorage:
    def test_save_and_load_roundtrip(self, storage):
        now = datetime.now()
        profile = UserProfile(
            user_id="roundtrip_user",
            created_at=now,
            mastery={
                "ml.python": MasteryEntry(score=0.8, confidence=0.9, last_updated=now, observation_count=3, source="observed"),
            },
            tags=["engineer"],
            version=0,
        )
        storage.save_profile(profile)
        loaded = storage.load_profile("roundtrip_user")

        assert loaded is not None
        assert loaded.user_id == "roundtrip_user"
        assert loaded.tags == ["engineer"]
        assert "ml.python" in loaded.mastery
        assert loaded.mastery["ml.python"].score == 0.8
        assert loaded.mastery["ml.python"].confidence == 0.9
        assert loaded.mastery["ml.python"].source == "observed"
        assert loaded.version == 1  # save increments version

    def test_append_and_load_observations(self, storage):
        event = ObservationEvent(
            user_id="obs_user",
            node_ids=["ml.python"],
            signal_strength=SignalStrength.STRONG,
            signal_direction=SignalDirection.KNOWS,
            evidence_type="user_corrects_ai",
            raw_excerpt="test excerpt",
            confidence_modifier=0.95,
        )
        storage.append_observation(event)

        loaded = storage.load_observations("obs_user")
        assert len(loaded) == 1
        assert loaded[0].user_id == "obs_user"
        assert loaded[0].node_ids == ["ml.python"]
        assert loaded[0].signal_strength == SignalStrength.STRONG
        assert loaded[0].signal_direction == SignalDirection.KNOWS
        assert loaded[0].evidence_type == "user_corrects_ai"

    def test_load_observations_with_since_filter(self, storage):
        old_time = datetime(2024, 1, 1, 0, 0, 0)
        new_time = datetime(2025, 6, 1, 0, 0, 0)

        event_old = ObservationEvent(
            user_id="filter_user",
            node_ids=["ml.python"],
            signal_strength=SignalStrength.WEAK,
            signal_direction=SignalDirection.KNOWS,
            evidence_type="uses_terminology",
            timestamp=old_time,
        )
        event_new = ObservationEvent(
            user_id="filter_user",
            node_ids=["ml.cnn"],
            signal_strength=SignalStrength.MEDIUM,
            signal_direction=SignalDirection.DOESNT_KNOW,
            evidence_type="user_confused",
            timestamp=new_time,
        )
        storage.append_observation(event_old)
        storage.append_observation(event_new)

        # Filter: only events since 2025-01-01
        since = datetime(2025, 1, 1, 0, 0, 0)
        loaded = storage.load_observations("filter_user", since=since)
        assert len(loaded) == 1
        assert loaded[0].node_ids == ["ml.cnn"]

    def test_load_nonexistent_profile_returns_none(self, storage):
        result = storage.load_profile("nonexistent_user_abc")
        assert result is None


# ── Decision engine edge cases ──────────────────────────────────────

class TestDecisionEngine:
    def test_find_nearest_known_no_known_nodes_returns_none(self, graph):
        profile = UserProfile(user_id="empty_user")
        result = find_nearest_known(graph, profile, "ml.transformer")
        assert result is None

    def test_decide_with_propagated_only_mastery(self, graph):
        profile = UserProfile(user_id="prop_user")
        # Add a propagated-only entry with low confidence
        profile.mastery["ml.transformer"] = MasteryEntry(
            score=0.6,
            confidence=0.3,  # < 0.4 threshold
            source="propagated",
        )
        plan = decide(graph, profile, "ml.transformer")
        assert plan.strategy == ExplanationStrategy.UNCERTAIN

    def test_anchor_strategy_returns_valid_path(self, graph):
        profile = UserProfile(user_id="anchor_user")
        # User knows attention well
        profile.mastery["ml.attention"] = MasteryEntry(
            score=0.9,
            confidence=0.8,
            source="observed",
        )
        # User does NOT know transformer, but with enough confidence to avoid UNCERTAIN
        profile.mastery["ml.transformer"] = MasteryEntry(
            score=0.2,
            confidence=0.6,
            source="observed",
        )
        plan = decide(graph, profile, "ml.transformer")
        assert plan.strategy == ExplanationStrategy.ANCHOR
        assert plan.anchor_node_id == "ml.attention"
        assert plan.anchor_path is not None
        assert len(plan.anchor_path) >= 2
        assert plan.anchor_path[0] == "ml.attention"
        assert plan.anchor_path[-1] == "ml.transformer"

    def test_decide_skip_for_high_mastery(self, graph):
        profile = UserProfile(user_id="skip_user")
        profile.mastery["ml.python"] = MasteryEntry(
            score=0.95,
            confidence=0.8,
            source="observed",
        )
        plan = decide(graph, profile, "ml.python")
        assert plan.strategy == ExplanationStrategy.SKIP

    def test_decide_full_when_no_anchor(self, graph):
        profile = UserProfile(user_id="full_user")
        # User has low mastery on target and no known prerequisites
        profile.mastery["ml.moe"] = MasteryEntry(
            score=0.1,
            confidence=0.8,
            source="observed",
        )
        plan = decide(graph, profile, "ml.moe")
        assert plan.strategy == ExplanationStrategy.FULL


# ── Context edge cases ──────────────────────────────────────────────

class TestConversationContext:
    def test_get_context_with_max_turns(self):
        ctx = ConversationContext()
        for i in range(10):
            ctx.add_turn("user1", f"message {i}", "user")

        # Request only last 3 turns
        turns = ctx.get_context("user1", max_turns=3)
        assert len(turns) == 3
        assert turns[0]["text"] == "message 7"
        assert turns[2]["text"] == "message 9"

    def test_get_context_nonexistent_user(self):
        ctx = ConversationContext()
        turns = ctx.get_context("ghost_user")
        assert turns == []

    def test_context_text_formatting(self):
        ctx = ConversationContext()
        ctx.add_turn("user1", "Hello!", "user")
        ctx.add_turn("user1", "Hi there!", "assistant")

        text = ctx.get_context_text("user1")
        assert "[user]: Hello!" in text
        assert "[assistant]: Hi there!" in text
        assert text == "[user]: Hello!\n[assistant]: Hi there!"

    def test_get_context_text_empty_user(self):
        ctx = ConversationContext()
        text = ctx.get_context_text("nobody")
        assert text == ""


# ── Export compact ──────────────────────────────────────────────────

class TestExportCompact:
    def test_export_with_tags(self, graph):
        now = datetime.now()
        profile = UserProfile(
            user_id="tag_user",
            mastery={
                "ml.python": MasteryEntry(score=0.9, confidence=0.8, last_updated=now, source="observed"),
            },
            tags=["ml-engineer", "python-expert"],
        )
        result = export_profile(profile, graph)
        assert "ARCHETYPE: ml-engineer, python-expert" in result
        assert "KNOWS WELL:" in result

    def test_export_with_decayed_confidence(self, graph):
        # Entry from 1 year ago -- confidence should decay below 0.3
        old_time = datetime.now() - timedelta(days=365)
        profile = UserProfile(
            user_id="decay_user",
            mastery={
                "ml.python": MasteryEntry(
                    score=0.9,
                    confidence=0.7,
                    last_updated=old_time,
                    source="observed",
                ),
            },
        )
        result = export_profile(profile, graph)
        # After ~365 days with 90-day half-life, confidence should be very low
        # 0.7 * exp(-365 * ln2/90) ~ 0.7 * 0.054 ~ 0.038 < 0.3
        # So it should appear in UNCERTAIN
        assert "UNCERTAIN:" in result
        assert "Python Programming" in result

    def test_export_categorization(self, graph):
        now = datetime.now()
        profile = UserProfile(
            user_id="cat_user",
            mastery={
                "ml.python": MasteryEntry(score=0.95, confidence=0.8, last_updated=now, source="observed"),
                "ml.cnn": MasteryEntry(score=0.6, confidence=0.7, last_updated=now, source="observed"),
                "ml.moe": MasteryEntry(score=0.2, confidence=0.8, last_updated=now, source="observed"),
            },
        )
        result = export_profile(profile, graph)
        assert "KNOWS WELL:" in result
        assert "KNOWS SOMEWHAT:" in result
        assert "DOESN'T KNOW:" in result
