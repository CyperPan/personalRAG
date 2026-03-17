"""FastAPI REST API server (optional, requires `pip install knowledge-mastery[api]`)."""

from __future__ import annotations

from pathlib import Path

from knowledge_mastery.engine import KnowledgeMasteryEngine

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError:
    raise ImportError("Install API dependencies: pip install knowledge-mastery[api]")


app = FastAPI(title="Knowledge Mastery API", version="0.1.0")

# Default engine — override via environment or startup
_engine: KnowledgeMasteryEngine | None = None


def get_engine() -> KnowledgeMasteryEngine:
    global _engine
    if _engine is None:
        graph_dir = Path(__file__).parent.parent.parent.parent / "graphs"
        _engine = KnowledgeMasteryEngine(graph_dir=graph_dir)
    return _engine


class ObserveRequest(BaseModel):
    user_id: str
    text: str
    role: str = "user"


class DecideRequest(BaseModel):
    user_id: str
    node_ids: list[str]


class ColdStartAnswer(BaseModel):
    user_id: str
    node_id: str
    knows: bool


@app.post("/v1/observe")
def observe(req: ObserveRequest):
    engine = get_engine()
    events = engine.observe(req.user_id, req.text, req.role)
    return {
        "events": [
            {
                "node_ids": e.node_ids,
                "signal_strength": e.signal_strength.value,
                "signal_direction": e.signal_direction.value,
                "evidence_type": e.evidence_type,
            }
            for e in events
        ]
    }


@app.get("/v1/users/{user_id}/mastery/{node_id}")
def get_mastery(user_id: str, node_id: str):
    engine = get_engine()
    entry = engine.get_mastery(user_id, node_id)
    return {
        "node_id": node_id,
        "score": entry.score,
        "confidence": entry.confidence,
        "source": entry.source,
    }


@app.get("/v1/users/{user_id}/profile")
def get_profile(user_id: str):
    engine = get_engine()
    profile = engine.get_profile(user_id)
    return {
        "user_id": profile.user_id,
        "mastery": {
            nid: {
                "score": e.score,
                "confidence": e.confidence,
                "source": e.source,
                "observation_count": e.observation_count,
            }
            for nid, e in profile.mastery.items()
        },
        "tags": profile.tags,
    }


@app.post("/v1/users/{user_id}/decide")
def decide_explanation(user_id: str, req: DecideRequest):
    engine = get_engine()
    plans = engine.decide_explanation_batch(req.user_id, req.node_ids)
    return {
        "plans": [
            {
                "target": p.target_node_id,
                "strategy": p.strategy.value,
                "anchor": p.anchor_node_id,
                "anchor_path": p.anchor_path,
                "context_hint": p.context_hint,
            }
            for p in plans
        ]
    }


@app.get("/v1/users/{user_id}/cold-start")
def cold_start(user_id: str, max_questions: int = 5):
    engine = get_engine()
    questions = engine.get_cold_start_questions(user_id, max_questions)
    return {
        "questions": [
            {
                "node_id": q.node_id,
                "name": q.node_name,
                "domain": q.domain,
                "prompt": q.prompt,
            }
            for q in questions
        ]
    }


@app.post("/v1/users/{user_id}/cold-start/answer")
def cold_start_answer(user_id: str, req: ColdStartAnswer):
    engine = get_engine()
    engine.submit_cold_start_answer(req.user_id, req.node_id, req.knows)
    return {"status": "ok"}


@app.get("/v1/users/{user_id}/export")
def export_profile(user_id: str, token_budget: int = 4096):
    engine = get_engine()
    text = engine.export_profile(user_id, token_budget)
    return {"profile_text": text}


@app.get("/v1/graph/search")
def search_graph(q: str, limit: int = 10):
    engine = get_engine()
    return {"results": engine.search_nodes(q, limit)}
