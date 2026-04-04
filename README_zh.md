# personalRAG

**知识掌握度画像 Agent —— 根据用户已有知识，自适应调整 AI 解释深度。**

[English Documentation](README.md)

---

personalRAG 持续观察用户交互，构建知识画像，然后告诉 AI 系统*如何*向这个用户解释内容：

- **精通 PyTorch？** 跳过基础，直接给结论
- **没听过 Diffusion？** 找到用户已知的最近概念，通过类比解释
- **不确定？** 使用中等水平，观察反应

## 核心思想

把推荐系统的"用户是否喜欢该物品"替换为"用户是否已掌握该知识点"：

| 推荐系统 | personalRAG |
|---------|-------------|
| User-Item 评分矩阵 | User-Knowledge 掌握度矩阵 |
| 评分 1-5 星 | 掌握度 0.0-1.0 |
| 推荐得分高 → 展示 | 掌握度高 → 跳过解释 |
| 协同过滤 | 相似知识背景用户互相推断 |
| 冷启动 | 用高区分度知识点快速画像 |

## 快速开始

```bash
git clone https://github.com/CyperPan/personalRAG.git
cd personalRAG
pip install -e ".[dev]"
```

### CLI 交互演示

```bash
python -m knowledge_mastery.cli
```

```
You> 我熟悉 transformer 和 PyTorch
  Detected 2 signal(s):
     [strong] knows: ml.transformer, ml.pytorch

You> 什么是 diffusion model?
  Detected 1 signal(s):
     [strong] doesn't know: ml.diffusion

You> /profile                      # 查看掌握度画像
You> /explain transformer          # 查看解释策略
You> /sync                         # 同步到 Claude Code 记忆
You> /save                         # 保存为 Markdown 到 obs_note
You> /set ml.python 0.95           # 手动设定掌握度
You> /cold-start                   # 快速画像问答
```

### Python API

```python
from knowledge_mastery import KnowledgeMasteryEngine

engine = KnowledgeMasteryEngine(graph_dir="graphs/", db_path="profile.db")

# 观测对话
engine.observe("user1", "我很熟悉 PyTorch")
engine.observe("user1", "什么是 diffusion model?")

# 获取解释策略
plan = engine.decide_explanation("user1", "ml.diffusion")
print(plan.strategy)       # ExplanationStrategy.FULL
print(plan.context_hint)   # "User doesn't know 'Diffusion Models'. Explain from basics."

# 扫描项目
engine.analyze_project("user1", "~/my-ml-project")
engine.analyze_git("user1", "~/my-ml-project")

# 手动编辑（最高优先级，永不被覆盖）
engine.set_mastery("user1", "ml.python", 0.95)

# 同步到 Claude Code 记忆
engine.sync_to_claude_memory("user1")

# 导出为 Markdown
engine.save_profile_md("user1", "~/obs_note")
```

## Claude Code 集成

一条命令将知识画像同步到 Claude Code 记忆系统：

```bash
You> /sync
  Profile synced to Claude Code memory:
  ~/.claude/projects/-Users-you/memory/knowledge_profile_demo_user.md
```

```python
# 或通过 API
engine.sync_to_claude_memory("user1")
```

同步后，Claude Code 在每次新对话中自动读取你的画像：
- 跳过你已掌握的概念的解释
- 将不熟悉的概念锚定到你已知的知识
- 对不确定的领域使用中等难度

同步的记忆文件是标准 Markdown —— 你可以直接打开编辑掌握度分数。

### 项目级同步

```python
# 同步到特定项目的记忆作用域
engine.sync_to_claude_memory("user1", project_dir="~/my-project")
```

## Markdown 画像导出

将画像保存为可读可编辑的 Markdown 文件：

```bash
You> /save              # 保存到 ~/obs_note/
You> /save ~/notes      # 保存到自定义目录
You> /load              # 编辑后重新导入
```

导出格式：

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

直接编辑 Score 列，然后 `/load` 重新导入。用户编辑始终是最高优先级。

## 工作原理

### 6 个信息获取通道

```
对话流 (6个检测器) ──→ 正则 + LLM 语义分析
  显式声明:  "我懂X" / "I don't know Y"
  基础提问:  "什么是X?"
  纠正AI:    "不对，其实是..." (最强信号)
  表达困惑:  "还是不明白"
  写代码:    import torch, nn.Conv2d
  术语使用:  自然使用领域术语
项目文件扫描 ──→ requirements.txt / pyproject.toml / imports
Git 历史分析 ──→ commit 模式、文件类型、diff
冷启动探测   ──→ 高区分度问题
用户自编辑   ──→ 手动设定分数 (最高优先级)
```

### 5 种输出策略

| 用户掌握度 | 策略 | AI 行为 |
|-----------|------|--------|
| score > 0.8，高置信 | **SKIP** | 直接给结论 |
| score 0.5-0.8 | **BRIEF** | 一句话带过关键点 |
| score < 0.5，有锚点 | **ANCHOR** | 从用户已知概念类比展开 |
| score < 0.5，无锚点 | **FULL** | 从头讲 |
| 置信度不足 | **UNCERTAIN** | 中等水平讲，观察反应 |

### 核心算法

- **贝叶斯评分**: Beta 分布——同时追踪掌握度和置信度
- **置信度衰减**: 90 天半衰期，反映自然遗忘
- **DAG 传播**: 懂 Transformer → 推断懂 Attention（向下）；不懂线性代数 → 阻断矩阵分解（向上）
- **优先级体系**: `user_edit` > `observed` > `cold_start` > `propagated` > `predicted`

## 知识图谱

内置机器学习领域知识图谱（28 个节点，35 条边，5 个层级）：

```
Level 0 (基础):    线性代数, 概率统计, 微积分, Python
Level 1 (经典ML):  线性/逻辑回归, 决策树, SVM, 聚类
Level 2 (DL基础):  神经网络, 反向传播, CNN, RNN, PyTorch
Level 3 (高级DL):  Attention, Transformer, BERT, GPT, GAN, VAE, 强化学习
Level 4 (前沿):    Diffusion, MoE, RLHF, 多模态, 量化, 分布式训练
```

通过在 `graphs/` 目录下创建 YAML 文件添加自定义领域：

```yaml
domain:
  id: web
  name: Web 开发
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

## 项目结构

```
personalRAG/
├── graphs/ml.yaml                  # 知识图谱 (YAML)
├── src/knowledge_mastery/
│   ├── engine.py                   # 主入口 API
│   ├── graph_loader.py             # YAML → 内存 DAG
│   ├── editor.py                   # 用户自编辑接口
│   ├── cli.py                      # 交互式 CLI
│   ├── models/                     # 数据模型
│   ├── observer/                   # 信号提取管线
│   │   ├── pipeline.py             # 检测器编排
│   │   ├── context.py              # 多轮上下文
│   │   └── detectors/              # 7 个检测器
│   ├── scoring/                    # 贝叶斯更新 + DAG 传播
│   ├── decision/                   # 输出策略引擎
│   ├── analyzers/                  # Git + 项目文件分析器
│   ├── cold_start/                 # 快速画像
│   ├── export/                     # 输出格式
│   │   ├── compact.py              # System prompt (XML)
│   │   ├── markdown.py             # Markdown 导出/导入
│   │   └── claude_memory.py        # Claude Code 记忆同步
│   ├── storage/                    # SQLite 持久化
│   └── api/                        # FastAPI REST API
└── tests/                          # 151 个测试
```

## CLI 命令

| 命令 | 说明 |
|------|------|
| `/profile` | 查看掌握度画像 |
| `/explain <concept>` | 查看解释策略 |
| `/sync [project]` | 同步画像到 Claude Code 记忆 |
| `/save [dir]` | 保存画像为 Markdown（默认 ~/obs_note） |
| `/load [file]` | 加载编辑后的 Markdown 画像 |
| `/export` | 导出紧凑格式（用于 system prompt） |
| `/cold-start` | 快速画像问答 |
| `/search <query>` | 搜索知识图谱 |
| `/scan-git <path>` | 分析 git 仓库历史 |
| `/scan-project <path>` | 扫描项目文件 |
| `/set <node> <0-1>` | 手动设定掌握度 |
| `/remove <node>` | 删除掌握度记录 |
| `/edit` | 导出可编辑 YAML |
| `/import` | 导入编辑后的 YAML |

## REST API

```bash
pip install -e ".[dev,api]"
uvicorn knowledge_mastery.api.server:app --reload
```

```bash
curl -X POST localhost:8000/v1/observe \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1", "text":"我熟悉 transformers"}'

curl -X POST localhost:8000/v1/users/u1/decide \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1", "node_ids":["ml.transformer"]}'

curl localhost:8000/v1/users/u1/export
```

## 测试

```bash
pytest tests/ -v
pytest tests/ --cov=knowledge_mastery
```

## 技术栈

| 组件 | 选型 |
|------|------|
| 语言 | Python 3.11+ |
| 图操作 | networkx |
| 存储 | SQLite |
| API | FastAPI |
| LLM 集成 | litellm (可选) |
| 测试 | pytest + hypothesis |

## 开源协议

MIT
