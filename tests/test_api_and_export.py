"""Tests for the API server endpoints and the compact export module."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from knowledge_mastery.api import server
from knowledge_mastery.api.server import app
from knowledge_mastery.engine import KnowledgeMasteryEngine
from knowledge_mastery.export.compact import export_profile
from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.profile import MasteryEntry, UserProfile

GRAPHS_DIR = Path(__file__).parent.parent / "graphs"


# ── Fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def engine(tmp_path):
    """Create an engine backed by a temp database."""
    db_path = tmp_path / "test.db"
    return KnowledgeMasteryEngine(graph_dir=GRAPHS_DIR, db_path=db_path)


@pytest.fixture
def client(engine):
    """Create a FastAPI TestClient with the engine injected."""
    server._engine = engine
    yield TestClient(app)
    server._engine = None


@pytest.fixture
def graph():
    """Load the knowledge graph."""
    g = KnowledgeGraph()
    g.load_directory(GRAPHS_DIR)
    return g


# ═══════════════════════════════════════════════════════════════════
# API SERVER TESTS
# ═══════════════════════════════════════════════════════════════════


class TestObserveEndpoint:
    def test_observe_user_message(self, client):
        resp = client.post(
            "/v1/observe",
            json={"user_id": "u1", "text": "I know transformers well", "role": "user"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "events" in body
        # A user claiming knowledge should produce at least one event
        assert len(body["events"]) > 0
        evt = body["events"][0]
        assert "node_ids" in evt
        assert "signal_strength" in evt
        assert "signal_direction" in evt
        assert "evidence_type" in evt

    def test_observe_ai_message_no_events(self, client):
        resp = client.post(
            "/v1/observe",
            json={
                "user_id": "u1",
                "text": "Attention is a mechanism used in neural networks.",
                "role": "assistant",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["events"] == []


class TestMasteryEndpoint:
    def test_get_mastery_existing(self, client):
        # Seed some mastery via observation
        client.post(
            "/v1/observe",
            json={"user_id": "u2", "text": "I know PyTorch very well"},
        )
        resp = client.get("/v1/users/u2/mastery/ml.pytorch")
        assert resp.status_code == 200
        body = resp.json()
        assert body["node_id"] == "ml.pytorch"
        assert body["score"] > 0.5
        assert body["confidence"] > 0.0

    def test_get_mastery_nonexistent(self, client):
        resp = client.get("/v1/users/u_new/mastery/ml.transformer")
        assert resp.status_code == 200
        body = resp.json()
        assert body["node_id"] == "ml.transformer"
        # Default score for unknown mastery
        assert body["score"] == pytest.approx(0.5)
        assert body["confidence"] == pytest.approx(0.0)
        assert body["source"] == "default"


class TestProfileEndpoint:
    def test_empty_profile(self, client):
        resp = client.get("/v1/users/u_empty/profile")
        assert resp.status_code == 200
        body = resp.json()
        assert body["user_id"] == "u_empty"
        assert body["mastery"] == {}
        assert body["tags"] == []

    def test_populated_profile(self, client):
        client.post(
            "/v1/observe",
            json={"user_id": "u3", "text": "I know attention mechanisms"},
        )
        resp = client.get("/v1/users/u3/profile")
        assert resp.status_code == 200
        body = resp.json()
        assert body["user_id"] == "u3"
        assert len(body["mastery"]) > 0
        # Each mastery entry should have required keys
        for nid, entry in body["mastery"].items():
            assert "score" in entry
            assert "confidence" in entry
            assert "source" in entry
            assert "observation_count" in entry


class TestDecideEndpoint:
    def test_decide_with_node_ids(self, client):
        resp = client.post(
            "/v1/users/u4/decide",
            json={"user_id": "u4", "node_ids": ["ml.transformer"]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "plans" in body
        assert len(body["plans"]) == 1
        plan = body["plans"][0]
        assert plan["target"] == "ml.transformer"
        assert "strategy" in plan
        assert "anchor" in plan
        assert "context_hint" in plan


class TestColdStartEndpoint:
    def test_get_cold_start_questions(self, client):
        resp = client.get("/v1/users/u5/cold-start?max_questions=3")
        assert resp.status_code == 200
        body = resp.json()
        assert "questions" in body
        assert len(body["questions"]) <= 3
        if body["questions"]:
            q = body["questions"][0]
            assert "node_id" in q
            assert "name" in q
            assert "domain" in q
            assert "prompt" in q

    def test_submit_cold_start_answer(self, client):
        resp = client.post(
            "/v1/users/u6/cold-start/answer",
            json={"user_id": "u6", "node_id": "ml.transformer", "knows": True},
        )
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}
        # Verify mastery was updated
        mastery_resp = client.get("/v1/users/u6/mastery/ml.transformer")
        body = mastery_resp.json()
        assert body["score"] > 0.5
        assert body["source"] == "cold_start"


class TestExportEndpoint:
    def test_export_returns_profile_text(self, client):
        resp = client.get("/v1/users/u7/export")
        assert resp.status_code == 200
        body = resp.json()
        assert "profile_text" in body
        assert "<user-knowledge-profile" in body["profile_text"]
        assert "INSTRUCTION:" in body["profile_text"]
        assert "</user-knowledge-profile>" in body["profile_text"]


class TestGraphSearchEndpoint:
    def test_search_by_query(self, client):
        resp = client.get("/v1/graph/search", params={"q": "transformer"})
        assert resp.status_code == 200
        body = resp.json()
        assert "results" in body
        assert len(body["results"]) > 0
        result = body["results"][0]
        assert "id" in result
        assert "name" in result
        assert "domain" in result
        assert "level" in result

    def test_search_no_results(self, client):
        resp = client.get("/v1/graph/search", params={"q": "zzz_nonexistent_xyz"})
        assert resp.status_code == 200
        assert resp.json()["results"] == []

    def test_search_respects_limit(self, client):
        resp = client.get("/v1/graph/search", params={"q": "a", "limit": 2})
        assert resp.status_code == 200
        assert len(resp.json()["results"]) <= 2


# ═══════════════════════════════════════════════════════════════════
# EXPORT / COMPACT TESTS
# ═══════════════════════════════════════════════════════════════════


class TestExportCompact:
    def test_export_empty_profile(self, graph):
        profile = UserProfile(user_id="empty")
        result = export_profile(profile, graph)
        assert "<user-knowledge-profile" in result
        assert "</user-knowledge-profile>" in result
        assert "INSTRUCTION:" in result
        # No mastery categories should appear
        assert "KNOWS WELL:" not in result
        assert "KNOWS SOMEWHAT:" not in result
        assert "DOESN'T KNOW:" not in result

    def test_export_knows_well(self, graph):
        now = datetime.now()
        profile = UserProfile(user_id="expert")
        # Pick a node that exists in the graph
        node_id = next(iter(graph.nodes))
        profile.mastery[node_id] = MasteryEntry(
            score=0.95, confidence=0.8, last_updated=now, observation_count=5
        )
        result = export_profile(profile, graph)
        assert "KNOWS WELL:" in result
        assert "0.95" in result or "0.9" in result

    def test_export_knows_somewhat(self, graph):
        now = datetime.now()
        profile = UserProfile(user_id="mid")
        node_id = next(iter(graph.nodes))
        profile.mastery[node_id] = MasteryEntry(
            score=0.65, confidence=0.8, last_updated=now, observation_count=5
        )
        result = export_profile(profile, graph)
        assert "KNOWS SOMEWHAT:" in result

    def test_export_doesnt_know(self, graph):
        now = datetime.now()
        profile = UserProfile(user_id="beginner")
        node_id = next(iter(graph.nodes))
        profile.mastery[node_id] = MasteryEntry(
            score=0.2, confidence=0.8, last_updated=now, observation_count=5
        )
        result = export_profile(profile, graph)
        assert "DOESN'T KNOW:" in result

    def test_export_all_levels(self, graph):
        now = datetime.now()
        profile = UserProfile(user_id="mixed")
        nodes = list(graph.nodes.keys())
        assert len(nodes) >= 3, "Need at least 3 nodes for this test"

        profile.mastery[nodes[0]] = MasteryEntry(
            score=0.95, confidence=0.9, last_updated=now, observation_count=10
        )
        profile.mastery[nodes[1]] = MasteryEntry(
            score=0.65, confidence=0.9, last_updated=now, observation_count=10
        )
        profile.mastery[nodes[2]] = MasteryEntry(
            score=0.15, confidence=0.9, last_updated=now, observation_count=10
        )

        result = export_profile(profile, graph)
        assert "KNOWS WELL:" in result
        assert "KNOWS SOMEWHAT:" in result
        assert "DOESN'T KNOW:" in result
        assert "INSTRUCTION:" in result
        assert "<user-knowledge-profile" in result
        assert "</user-knowledge-profile>" in result

    def test_export_instruction_content(self, graph):
        profile = UserProfile(user_id="any")
        result = export_profile(profile, graph)
        assert "Skip explanations for concepts in KNOWS WELL" in result
        assert "For DOESN'T KNOW, explain from nearest known concept" in result

    def test_export_with_tags(self, graph):
        profile = UserProfile(user_id="tagged", tags=["visual-learner", "expert"])
        result = export_profile(profile, graph)
        assert "ARCHETYPE:" in result
        assert "visual-learner" in result
        assert "expert" in result

    def test_export_version_and_date(self, graph):
        profile = UserProfile(user_id="dated")
        result = export_profile(profile, graph)
        today = datetime.now().strftime("%Y-%m-%d")
        assert f'version="1"' in result
        assert f'updated="{today}"' in result

    def test_export_knows_well_sorted_descending(self, graph):
        now = datetime.now()
        nodes = list(graph.nodes.keys())
        assert len(nodes) >= 2, "Need at least 2 nodes"

        profile = UserProfile(user_id="sorted_hi")
        # Two knows_well entries with different scores
        profile.mastery[nodes[0]] = MasteryEntry(
            score=0.85, confidence=0.9, last_updated=now, observation_count=10
        )
        profile.mastery[nodes[1]] = MasteryEntry(
            score=0.95, confidence=0.9, last_updated=now, observation_count=10
        )
        result = export_profile(profile, graph)
        # The higher-scored one should appear first in the KNOWS WELL line
        knows_line = [l for l in result.split("\n") if l.startswith("KNOWS WELL:")][0]
        pos_95 = knows_line.index("0.95")
        pos_85 = knows_line.index("0.85")
        assert pos_95 < pos_85, "knows_well should be sorted descending by score"

    def test_export_doesnt_know_sorted_ascending(self, graph):
        now = datetime.now()
        nodes = list(graph.nodes.keys())
        assert len(nodes) >= 2, "Need at least 2 nodes"

        profile = UserProfile(user_id="sorted_lo")
        profile.mastery[nodes[0]] = MasteryEntry(
            score=0.4, confidence=0.9, last_updated=now, observation_count=10
        )
        profile.mastery[nodes[1]] = MasteryEntry(
            score=0.1, confidence=0.9, last_updated=now, observation_count=10
        )
        result = export_profile(profile, graph)
        dk_line = [l for l in result.split("\n") if l.startswith("DOESN'T KNOW:")][0]
        pos_10 = dk_line.index("0.10")
        pos_40 = dk_line.index("0.40")
        assert pos_10 < pos_40, "doesnt_know should be sorted ascending by score"

    def test_export_low_confidence_is_uncertain(self, graph):
        now = datetime.now()
        profile = UserProfile(user_id="uncertain")
        node_id = next(iter(graph.nodes))
        profile.mastery[node_id] = MasteryEntry(
            score=0.9, confidence=0.1, last_updated=now, observation_count=1
        )
        result = export_profile(profile, graph)
        # Low confidence should be categorized as UNCERTAIN regardless of score
        assert "UNCERTAIN:" in result
        assert "KNOWS WELL:" not in result
