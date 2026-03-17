# personalRAG

**A recommendation-system-inspired knowledge profiling agent that adapts AI output granularity based on what the user already knows.**

[中文文档](README_zh.md)

---

## What is personalRAG?

personalRAG is a **Knowledge Mastery Agent** — it continuously observes user interactions and builds a knowledge profile, then tells AI systems *how* to explain things to this specific user:

- **Expert in PyTorch?** → Skip the basics, give conclusions directly
- **New to Attention?** → Find the nearest concept the user already knows, explain by analogy
- **Uncertain?** → Use intermediate level, observe reaction

The core insight: **replace the recommendation system's "Will the user like this item?" with "Does the user already know this concept?"**

| Recommendation System | personalRAG |
|----------------------|-------------|
| User-Item rating matrix | User-Knowledge mastery matrix |
| Rating 1-5 stars | Mastery 0.0-1.0 |
| High score → show item | High mastery → skip explanation |
| Collaborative filtering | Similar knowledge profiles predict shared knowledge |
| Cold start | High-discrimination questions for quick profiling |

## Features

### 6 Information Channels

```
┌─ Conversation (6 detectors) ─→ Regex + LLM semantic analysis ──┐
│   Explicit statements: "I know X" / "I don't know Y"           │
│   Basic questions: "What is X?"                                 │
│   Corrections: "No, that's wrong..." (strongest signal)         │
│   Confusion: "I don't get it" / "还是不明白"                     │
│   Code writing: import torch, nn.Conv2d                         │
│   Terminology: natural use of domain terms                      │
├─ Project files ──→ ProjectAnalyzer ─────────────────────────────┤
│   Scan requirements.txt / pyproject.toml / Python imports       │
├─ Git history ──→ GitAnalyzer ───────────────────────────────────┤──→ Profile
│   Analyze commits, diffs, file types                            │
├─ AI response + user reaction ──→ ConversationContext ───────────┤
│   Multi-turn tracking for correction/confusion detection        │
├─ Cold start probing ──→ ColdStartProfiler ──────────────────────┤
│   High-discrimination questions for rapid profiling             │
└─ User self-edit ──→ ProfileEditor ──────────────────────────────┘
    set_mastery / bulk_edit / import YAML (highest priority)
```

### 5 Explanation Strategies

| User Mastery | Strategy | AI Behavior |
|-------------|----------|-------------|
| score > 0.8, high confidence | **SKIP** | Give conclusion directly |
| score 0.5-0.8 | **BRIEF** | Mention key points briefly |
| score < 0.5, anchor found | **ANCHOR** | Explain from nearest known concept by analogy |
| score < 0.5, no anchor | **FULL** | Explain from basics |
| low confidence | **UNCERTAIN** | Use intermediate level, observe reaction |

### Core Algorithms

- **Bayesian Scoring**: Beta distribution model — simultaneously tracks mastery and confidence
- **Confidence Decay**: 90-day half-life, reflecting natural forgetting
- **DAG Propagation**: Knows Transformer → infer knows Attention (downward); doesn't know Linear Algebra → block Matrix Factorization (upward)
- **Priority System**: `user_edit` > `observed` > `cold_start` > `propagated` > `predicted`

## Quick Start

### Installation

```bash
git clone https://github.com/CyperPan/personalRAG.git
cd personalRAG
pip install -e ".[dev]"        # Basic install
pip install -e ".[dev,api]"    # With REST API support
```

### CLI Demo

```bash
python -m knowledge_mastery.cli
```

```
You> I am familiar with transformers and PyTorch
  Detected 2 signal(s):
     [strong] knows: ml.transformer, ml.pytorch

You> What is diffusion model?
  Detected 1 signal(s):
     [strong] doesn't know: ml.diffusion

You> /profile                     # View mastery profile
You> /explain transformer         # Get explanation strategy
You> /export                      # Export for system prompt injection
You> /scan-git ~/my-project       # Analyze git history
You> /scan-project ~/my-project   # Scan project files
You> /set ml.python 0.95          # Manually set mastery level
You> /cold-start                  # Quick profiling Q&A
```

### Python API

```python
from knowledge_mastery import KnowledgeMasteryEngine

engine = KnowledgeMasteryEngine(graph_dir="graphs/", db_path="profile.db")

# Observe conversation
engine.observe("user1", "I know PyTorch very well")
engine.observe("user1", "What is diffusion model?")

# Get explanation strategy
plan = engine.decide_explanation("user1", "ml.diffusion")
print(plan.strategy)       # ExplanationStrategy.FULL
print(plan.context_hint)   # "User doesn't know 'Diffusion Models'. Explain from basics."

# Scan project
engine.analyze_project("user1", "~/my-ml-project")
engine.analyze_git("user1", "~/my-ml-project")

# Export for system prompt
print(engine.export_profile("user1"))
# <user-knowledge-profile version="1" updated="2026-03-17">
# KNOWS WELL: PyTorch (0.92)
# DOESN'T KNOW: Diffusion Models (0.15)
# INSTRUCTION: Skip explanations for KNOWS WELL. For DOESN'T KNOW, explain from nearest known concept.
# </user-knowledge-profile>

# User self-edit (highest priority, never overwritten)
engine.set_mastery("user1", "ml.python", 0.95)
```

### REST API

```bash
uvicorn knowledge_mastery.api.server:app --reload
```

```bash
# Submit conversation turn
curl -X POST localhost:8000/v1/observe \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1", "text":"I know transformers"}'

# Get explanation strategy
curl -X POST localhost:8000/v1/users/u1/decide \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1", "node_ids":["ml.transformer"]}'

# Export profile
curl localhost:8000/v1/users/u1/export
```

## Knowledge Graph

The system ships with a Machine Learning knowledge graph (28 nodes, 35 edges, 5 levels):

```
Level 0: Linear Algebra, Probability, Calculus, Python
Level 1: Linear/Logistic Regression, Decision Tree, SVM, Clustering
Level 2: Neural Network, Backprop, CNN, RNN, PyTorch
Level 3: Attention, Transformer, BERT, GPT, GAN, VAE, RL
Level 4: Diffusion, MoE, RLHF, Multimodal, Quantization, Distributed Training
```

Add custom domains by creating YAML files in `graphs/`:

```yaml
domain:
  id: web
  name: Web Development
nodes:
  - id: web.html
    name: HTML
    aliases: [html, markup]
    level: 0
    discrimination_power: 0.2
edges:
  - source: web.html
    target: web.css
    strength: 0.5
```

## Project Structure

```
personalRAG/
├── graphs/ml.yaml                  # Knowledge graph definitions
├── src/knowledge_mastery/
│   ├── engine.py                   # Main entry point
│   ├── graph_loader.py             # YAML → in-memory DAG
│   ├── editor.py                   # User self-edit interface
│   ├── cli.py                      # Interactive CLI
│   ├── models/                     # Data models
│   ├── observer/                   # Signal extraction pipeline
│   │   ├── pipeline.py             # Detector orchestration
│   │   ├── context.py              # Multi-turn context
│   │   └── detectors/              # 7 detectors
│   ├── scoring/                    # Bayesian update + DAG propagation
│   ├── decision/                   # Output strategy engine
│   ├── analyzers/                  # Git + project file analyzers
│   ├── cold_start/                 # Quick profiling
│   ├── export/                     # System prompt export
│   ├── storage/                    # SQLite persistence
│   └── api/                        # FastAPI REST API
└── tests/                          # 151 tests, 74% coverage
```

## Testing

```bash
pytest tests/ -v                              # Run all 151 tests
pytest tests/ --cov=knowledge_mastery         # With coverage report
```

## Tech Stack

| Component | Choice |
|-----------|--------|
| Language | Python 3.11+ |
| Graph | networkx |
| Storage | SQLite (local) |
| API | FastAPI |
| LLM Integration | litellm (optional) |
| Testing | pytest + hypothesis |

## Roadmap

- [ ] More knowledge domains (CS, Math, Web Dev)
- [ ] Collaborative filtering (multi-user matrix factorization)
- [ ] Fine-tuned small model for signal extraction
- [ ] PostgreSQL backend for service mode
- [ ] Token budget trimming for large profiles

## License

MIT
