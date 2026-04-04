# personalRAG

**Knowledge mastery profiling agent — adapts AI explanation depth based on what you already know.**

personalRAG observes how you interact with AI, builds a knowledge profile of what you know (and don't know), then tells AI systems *how* to explain things to you:

- **Know PyTorch well?** Skip the basics, give the conclusion.
- **Never heard of Diffusion?** Find the nearest concept you do know, explain by analogy.
- **Not sure?** Use intermediate level, watch your reaction.

## Core Idea

Replace the recommendation system's "does the user like this item" with "does the user know this concept":

| Recommendation System | personalRAG |
|----------------------|-------------|
| User-Item rating matrix | User-Knowledge mastery matrix |
| Rating 1-5 stars | Mastery 0.0-1.0 |
| High score → show item | High mastery → skip explanation |
| Collaborative filtering | Similar-background user inference |
| Cold start | High-discrimination questions for rapid profiling |

## Quick Start

```bash
git clone https://github.com/CyperPan/personalRAG.git
cd personalRAG
pip install -e ".[dev]"
```

### CLI Demo

```bash
python -m knowledge_mastery.cli
```

```
You> I'm familiar with transformer and PyTorch
  Detected 2 signal(s):
     [strong] knows: ml.transformer, ml.pytorch

You> What is diffusion model?
  Detected 1 signal(s):
     [strong] doesn't know: ml.diffusion

You> /profile                      # view mastery profile
You> /explain transformer          # see explanation strategy
You> /sync                         # sync to Claude Code memory
You> /save                         # save as Markdown to obs_note
You> /set ml.python 0.95           # manually set mastery
You> /cold-start                   # rapid profiling Q&A
```

### Python API

```python
from knowledge_mastery import KnowledgeMasteryEngine

engine = KnowledgeMasteryEngine(graph_dir="graphs/", db_path="profile.db")

# Observe conversation
engine.observe("user1", "I'm very familiar with PyTorch")
engine.observe("user1", "What is diffusion model?")

# Get explanation strategy
plan = engine.decide_explanation("user1", "ml.diffusion")
print(plan.strategy)       # ExplanationStrategy.FULL
print(plan.context_hint)   # "User doesn't know 'Diffusion Models'. Explain from basics."

# Scan project & git history
engine.analyze_project("user1", "~/my-ml-project")
engine.analyze_git("user1", "~/my-ml-project")

# Manual edit (highest priority, never overwritten)
engine.set_mastery("user1", "ml.python", 0.95)

# Sync to Claude Code memory
engine.sync_to_claude_memory("user1")

# Export as Markdown
engine.save_profile_md("user1", "~/obs_note")
```

## Claude Code Integration

One command syncs your knowledge profile into Claude Code's memory system:

```bash
# In CLI
You> /sync
  Profile synced to Claude Code memory:
  ~/.claude/projects/-Users-you/memory/knowledge_profile_demo_user.md
```

```python
# Or via API
engine.sync_to_claude_memory("user1")
```

After syncing, Claude Code reads your profile on every new conversation and automatically:
- Skips explanations for concepts you've mastered
- Anchors unfamiliar concepts to things you already know
- Uses intermediate level for uncertain areas

The synced memory file is a standard Markdown file — you can open it and edit mastery levels directly.

### Scoped Sync

```python
# Sync to a specific project's memory scope
engine.sync_to_claude_memory("user1", project_dir="~/my-project")
```

## Markdown Profile Export

Save your profile as a human-readable Markdown file:

```bash
You> /save              # saves to ~/obs_note/
You> /save ~/notes      # saves to custom directory
You> /load              # re-import after editing
```

The exported file looks like:

```markdown
## Mastered

| Concept | ID | Score | Confidence | Source |
|---------|-----|-------|------------|--------|
| Python Programming | `ml.python` | 0.95 | 1.00 | user_edit |
| Transformer Architecture | `ml.transformer` | 0.90 | 1.00 | user_edit |

## Unfamiliar

| Concept | ID | Score | Confidence | Source |
|---------|-----|-------|------------|--------|
| Diffusion Models | `ml.diffusion` | 0.23 | 0.12 | observed |
```

Edit the Score column directly, then `/load` to re-import. User edits are always highest priority.

## How It Works

### Signal Detection (6 channels)

```
Conversation (6 detectors) ──→ regex + LLM semantic analysis
  Explicit:    "I know X" / "I don't know Y"
  Questions:   "What is X?"
  Corrections: "No, actually..." (strongest signal)
  Confusion:   "I still don't get it"
  Code:        import torch, nn.Conv2d
  Terminology: natural use of domain terms
Project scan ──→ requirements.txt / pyproject.toml / imports
Git history  ──→ commit patterns, file types, diffs
Cold start   ──→ high-discrimination questions
User edit    ──→ manual score override (top priority)
```

### Explanation Strategies

| User Mastery | Strategy | AI Behavior |
|-------------|----------|-------------|
| score > 0.8, high confidence | **SKIP** | Give conclusion directly |
| score 0.5-0.8 | **BRIEF** | One-liner on key points |
| score < 0.5, has anchor | **ANCHOR** | Analogize from known concept |
| score < 0.5, no anchor | **FULL** | Explain from basics |
| low confidence | **UNCERTAIN** | Intermediate level, observe |

### Scoring

- **Bayesian**: Beta distribution — tracks both mastery and confidence
- **Confidence decay**: 90-day half-life, reflects natural forgetting
- **DAG propagation**: knows Transformer → infer knows Attention (downward); doesn't know linear algebra → block matrix factorization (upward)
- **Priority**: `user_edit` > `observed` > `cold_start` > `propagated` > `predicted`

## Knowledge Graph

Built-in ML domain graph (28 nodes, 35 edges, 5 levels):

```
Level 0 (Foundations):  Linear Algebra, Probability, Calculus, Python
Level 1 (Classical ML): Linear/Logistic Regression, Decision Tree, SVM, Clustering
Level 2 (DL Basics):    Neural Network, Backprop, CNN, RNN, PyTorch
Level 3 (Advanced DL):  Attention, Transformer, BERT, GPT, GAN, VAE, RL
Level 4 (Frontier):     Diffusion, MoE, RLHF, Multimodal, Quantization, Distributed Training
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
├── graphs/ml.yaml                  # Knowledge graph (YAML)
├── src/knowledge_mastery/
│   ├── engine.py                   # Main API
│   ├── graph_loader.py             # YAML → in-memory DAG
│   ├── editor.py                   # User self-edit interface
│   ├── cli.py                      # Interactive CLI
│   ├── models/                     # Data models
│   ├── observer/                   # Signal extraction pipeline
│   │   ├── pipeline.py             # Detector orchestration
│   │   ├── context.py              # Multi-turn context
│   │   └── detectors/              # 7 detectors
│   ├── scoring/                    # Bayesian update + DAG propagation
│   ├── decision/                   # Explanation strategy engine
│   ├── analyzers/                  # Git + project file analyzers
│   ├── cold_start/                 # Rapid profiling
│   ├── export/                     # Output formats
│   │   ├── compact.py              # System prompt (XML)
│   │   ├── markdown.py             # Markdown file export/import
│   │   └── claude_memory.py        # Claude Code memory sync
│   ├── storage/                    # SQLite persistence
│   └── api/                        # FastAPI REST API
└── tests/                          # 151 tests
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `/profile` | Show mastery profile |
| `/explain <concept>` | Get explanation strategy |
| `/sync [project]` | Sync profile into Claude Code memory |
| `/save [dir]` | Save profile as Markdown (default: ~/obs_note) |
| `/load [file]` | Load edited Markdown profile |
| `/export` | Export compact format for system prompt |
| `/cold-start` | Run rapid profiling Q&A |
| `/search <query>` | Search knowledge graph |
| `/scan-git <path>` | Analyze git repo history |
| `/scan-project <path>` | Scan project files |
| `/set <node> <0-1>` | Manually set mastery level |
| `/remove <node>` | Remove a mastery entry |
| `/edit` | Export editable YAML |
| `/import` | Import edited YAML |

## REST API

```bash
pip install -e ".[dev,api]"
uvicorn knowledge_mastery.api.server:app --reload
```

```bash
curl -X POST localhost:8000/v1/observe \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1", "text":"I know transformers"}'

curl -X POST localhost:8000/v1/users/u1/decide \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1", "node_ids":["ml.transformer"]}'

curl localhost:8000/v1/users/u1/export
```

## Testing

```bash
pytest tests/ -v
pytest tests/ --cov=knowledge_mastery
```

## Tech Stack

| Component | Choice |
|-----------|--------|
| Language | Python 3.11+ |
| Graph | networkx |
| Storage | SQLite |
| API | FastAPI |
| LLM | litellm (optional) |
| Testing | pytest + hypothesis |

## License

MIT
