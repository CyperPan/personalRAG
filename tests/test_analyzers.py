"""Tests for GitAnalyzer and ProjectAnalyzer."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from knowledge_mastery.analyzers.git_analyzer import (
    EXTENSION_MAP,
    GitAnalyzer,
    _frequency_to_confidence,
)
from knowledge_mastery.analyzers.project_analyzer import (
    SKIP_DIRS,
    ProjectAnalyzer,
    _confidence_for_code_volume,
)
from knowledge_mastery.engine import KnowledgeMasteryEngine
from knowledge_mastery.models.events import SignalDirection, SignalStrength


GRAPHS_DIR = Path(__file__).parent.parent / "graphs"


@pytest.fixture
def engine(tmp_path):
    db_path = tmp_path / "test.db"
    return KnowledgeMasteryEngine(graph_dir=GRAPHS_DIR, db_path=db_path)


@pytest.fixture
def git_analyzer(engine):
    return GitAnalyzer(engine.graph)


@pytest.fixture
def project_analyzer(engine):
    return ProjectAnalyzer(engine.graph)


def _init_git_repo(repo_path: Path) -> None:
    """Initialize a git repo with test user config."""
    repo_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_path), check=True,
                    capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"],
                    cwd=str(repo_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"],
                    cwd=str(repo_path), check=True, capture_output=True)


def _git_add_commit(repo_path: Path, message: str, files: dict[str, str]) -> None:
    """Write files, git add, and git commit."""
    for name, content in files.items():
        fpath = repo_path / name
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content)
    subprocess.run(["git", "add", "."], cwd=str(repo_path), check=True,
                    capture_output=True)
    subprocess.run(["git", "commit", "-m", message], cwd=str(repo_path),
                    check=True, capture_output=True)


# ---------------------------------------------------------------------------
# GitAnalyzer tests
# ---------------------------------------------------------------------------


class TestFrequencyToConfidence:
    """Test the _frequency_to_confidence helper."""

    def test_single_commit(self):
        assert _frequency_to_confidence(1) == 0.3

    def test_few_commits(self):
        assert _frequency_to_confidence(3) == 0.3

    def test_five_commits(self):
        assert _frequency_to_confidence(5) == 0.6

    def test_ten_commits(self):
        assert _frequency_to_confidence(10) == 0.6

    def test_twenty_commits(self):
        assert _frequency_to_confidence(20) == 0.9

    def test_many_commits(self):
        assert _frequency_to_confidence(100) == 0.9


class TestGitAnalyzerRealRepo:
    """Test GitAnalyzer with a real tmp git repo."""

    def test_analyze_repo_with_python_files_and_ml_keywords(
        self, tmp_path, git_analyzer
    ):
        """Create a repo with .py files and ML-related commit messages."""
        repo = tmp_path / "repo"
        _init_git_repo(repo)

        _git_add_commit(repo, "Add neural network training script", {
            "train.py": "import torch\nmodel = torch.nn.Linear(10, 1)\n",
        })
        _git_add_commit(repo, "Implement transformer attention layer", {
            "attention.py": "import torch\nclass Attention:\n    pass\n",
        })

        events = git_analyzer.analyze(str(repo), user_id="user1")

        assert len(events) > 0
        # All events should have correct structure
        for ev in events:
            assert ev.user_id == "user1"
            assert ev.signal_strength == SignalStrength.WEAK
            assert ev.signal_direction == SignalDirection.KNOWS
            assert ev.evidence_type == "git_history"
            assert ev.confidence_modifier in (0.3, 0.6, 0.9)

        # Should detect python (from .py extension) and ML concepts from messages
        node_ids = {nid for ev in events for nid in ev.node_ids}
        assert "ml.python" in node_ids  # from .py extension alias "python"

    def test_non_git_directory_returns_empty(self, tmp_path, git_analyzer):
        """A plain directory (no .git) should return an empty list."""
        plain_dir = tmp_path / "not_a_repo"
        plain_dir.mkdir()
        events = git_analyzer.analyze(str(plain_dir), user_id="user1")
        assert events == []

    def test_import_statements_in_python_files(self, tmp_path, git_analyzer):
        """Commits with import torch / import sklearn should produce signals."""
        repo = tmp_path / "repo_imports"
        _init_git_repo(repo)

        # Initial commit (diff-tree needs a parent to show files, so use a
        # dummy initial commit first)
        _git_add_commit(repo, "initial commit", {
            "README.md": "# project\n",
        })
        _git_add_commit(repo, "add model", {
            "model.py": "import torch\nimport torch.nn as nn\n",
        })
        _git_add_commit(repo, "add sklearn utilities", {
            "utils.py": "from sklearn.ensemble import RandomForestClassifier\n",
        })

        events = git_analyzer.analyze(str(repo), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        # torch -> pytorch
        assert "ml.pytorch" in node_ids
        # sklearn -> scikit-learn / machine learning
        # The graph has ml.python with alias "python", ml.pytorch with alias "pytorch"
        # Check that at least pytorch is detected from import scanning

    def test_extension_mapping(self, tmp_path, git_analyzer):
        """Commits touching various file extensions should map correctly."""
        repo = tmp_path / "repo_ext"
        _init_git_repo(repo)

        # Need a parent commit so diff-tree shows files
        _git_add_commit(repo, "init", {"README.md": "init\n"})
        _git_add_commit(repo, "add code", {
            "app.py": "print('hello')\n",
            "style.css": "body { color: red; }\n",
            "index.html": "<html></html>\n",
        })

        events = git_analyzer.analyze(str(repo), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        # .py -> "python" alias -> ml.python node
        assert "ml.python" in node_ids

    def test_extension_map_keys(self):
        """Verify EXTENSION_MAP has expected extensions."""
        assert ".py" in EXTENSION_MAP
        assert ".js" in EXTENSION_MAP
        assert ".ts" in EXTENSION_MAP
        assert ".rs" in EXTENSION_MAP
        assert ".go" in EXTENSION_MAP
        assert "python" in EXTENSION_MAP[".py"]
        assert "javascript" in EXTENSION_MAP[".js"]
        assert "rust" in EXTENSION_MAP[".rs"]

    def test_multiple_commits_increase_confidence(self, tmp_path, git_analyzer):
        """Many commits for the same topic should yield higher confidence."""
        repo = tmp_path / "repo_many"
        _init_git_repo(repo)

        # Create 6 commits all touching .py files to get count >= 5 -> 0.6
        for i in range(6):
            _git_add_commit(repo, f"update script {i}", {
                f"script_{i}.py": f"x = {i}\n",
            })

        events = git_analyzer.analyze(str(repo), user_id="user1")
        # Find the python event
        python_events = [
            ev for ev in events
            if "ml.python" in ev.node_ids
        ]
        assert len(python_events) == 1
        # 6 commits with .py files -> count=6 -> confidence 0.6
        assert python_events[0].confidence_modifier == 0.6

    def test_commit_messages_with_ml_keywords(self, tmp_path, git_analyzer):
        """Commit messages containing knowledge graph aliases should produce events."""
        repo = tmp_path / "repo_keywords"
        _init_git_repo(repo)

        _git_add_commit(repo, "implement gradient descent optimizer", {
            "optimizer.py": "lr = 0.01\n",
        })

        events = git_analyzer.analyze(str(repo), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        # "gradient descent" is an alias for ml.backpropagation
        assert "ml.backpropagation" in node_ids


# ---------------------------------------------------------------------------
# ProjectAnalyzer tests
# ---------------------------------------------------------------------------


class TestConfidenceForCodeVolume:
    """Test the _confidence_for_code_volume helper."""

    def test_single_file(self):
        assert _confidence_for_code_volume(1) == 0.3

    def test_five_files(self):
        assert _confidence_for_code_volume(5) == 0.6

    def test_fifteen_files(self):
        assert _confidence_for_code_volume(15) == 0.9


class TestProjectAnalyzerEmpty:
    """Test ProjectAnalyzer on an empty directory."""

    def test_empty_directory(self, tmp_path, project_analyzer):
        empty = tmp_path / "empty_project"
        empty.mkdir()
        events = project_analyzer.analyze(str(empty), user_id="user1")
        assert events == []


class TestProjectAnalyzerRequirementsTxt:
    """Test ProjectAnalyzer with requirements.txt."""

    def test_requirements_with_known_packages(self, tmp_path, project_analyzer):
        proj = tmp_path / "proj_req"
        proj.mkdir()
        (proj / "requirements.txt").write_text(
            "torch>=2.0\nnumpy==1.24.0\nscikit-learn\n"
        )

        events = project_analyzer.analyze(str(proj), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        # torch -> pytorch
        assert "ml.pytorch" in node_ids
        # numpy -> ml.python (alias "numpy" resolves to ml.python)
        assert "ml.python" in node_ids

    def test_requirements_with_comments_and_flags(self, tmp_path, project_analyzer):
        """Comments and -r/-e lines should be skipped."""
        proj = tmp_path / "proj_req2"
        proj.mkdir()
        (proj / "requirements.txt").write_text(
            "# This is a comment\n"
            "-r other.txt\n"
            "torch\n"
            "  \n"
        )

        events = project_analyzer.analyze(str(proj), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}
        assert "ml.pytorch" in node_ids


class TestProjectAnalyzerPyprojectToml:
    """Test ProjectAnalyzer with pyproject.toml."""

    def test_pyproject_with_dependencies(self, tmp_path, project_analyzer):
        proj = tmp_path / "proj_pyproject"
        proj.mkdir()
        (proj / "pyproject.toml").write_text(
            '[project]\n'
            'name = "my-project"\n'
            'dependencies = [\n'
            '    "torch>=2.0",\n'
            '    "numpy",\n'
            '    "transformers>=4.30",\n'
            ']\n'
        )

        events = project_analyzer.analyze(str(proj), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        # pyproject.toml existence -> "python" -> ml.python
        assert "ml.python" in node_ids
        # torch -> pytorch
        assert "ml.pytorch" in node_ids
        # transformers -> transformer, bert, gpt, huggingface
        assert "ml.transformer" in node_ids


class TestProjectAnalyzerSetupPy:
    """Test ProjectAnalyzer with setup.py containing install_requires."""

    def test_setup_py_with_install_requires(self, tmp_path, project_analyzer):
        proj = tmp_path / "proj_setup"
        proj.mkdir()
        (proj / "setup.py").write_text(
            "from setuptools import setup\n"
            "setup(\n"
            '    name="mypackage",\n'
            "    install_requires=[\n"
            '        "torch",\n'
            '        "deepspeed",\n'
            '        "numpy",\n'
            "    ],\n"
            ")\n"
        )

        events = project_analyzer.analyze(str(proj), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        # setup.py existence -> "python"
        assert "ml.python" in node_ids
        # setup.py is parsed with _parse_generic_python_deps which scans for
        # patterns in PYTHON_IMPORT_MAP against the whole file text
        # "torch" -> pytorch, deep learning
        assert "ml.pytorch" in node_ids
        # "deepspeed" -> distributed training, deepspeed
        assert "ml.distributed_training" in node_ids


class TestProjectAnalyzerPythonImports:
    """Test ProjectAnalyzer scanning Python source files for imports."""

    def test_python_files_with_various_imports(self, tmp_path, project_analyzer):
        proj = tmp_path / "proj_imports"
        proj.mkdir()
        src = proj / "src"
        src.mkdir()

        (src / "model.py").write_text(
            "import torch\n"
            "import torch.nn as nn\n"
            "from transformers import AutoModel\n"
        )
        (src / "train.py").write_text(
            "from sklearn.model_selection import train_test_split\n"
            "import deepspeed\n"
        )

        events = project_analyzer.analyze(str(proj), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        assert "ml.pytorch" in node_ids
        assert "ml.transformer" in node_ids
        assert "ml.distributed_training" in node_ids

    def test_non_import_lines_are_ignored(self, tmp_path, project_analyzer):
        """Lines that aren't import/from statements should not trigger matches."""
        proj = tmp_path / "proj_noimport"
        proj.mkdir()
        (proj / "script.py").write_text(
            "# import torch\n"
            "x = 'from sklearn import something'\n"
            "print('hello')\n"
        )

        events = project_analyzer.analyze(str(proj), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        # Neither torch nor sklearn should appear because the lines don't
        # start with "import" or "from"
        assert "ml.pytorch" not in node_ids


class TestProjectAnalyzerSkipDirs:
    """Test that .git, __pycache__, node_modules are skipped."""

    def test_skipped_directories_not_scanned(self, tmp_path, project_analyzer):
        proj = tmp_path / "proj_skip"
        proj.mkdir()

        # Put a Python file with torch import inside __pycache__
        pycache = proj / "__pycache__"
        pycache.mkdir()
        (pycache / "cached.py").write_text("import torch\n")

        # Put a Python file inside node_modules
        nm = proj / "node_modules"
        nm.mkdir()
        (nm / "something.py").write_text("import torch\n")

        # Put a Python file inside .git
        git_dir = proj / ".git"
        git_dir.mkdir()
        (git_dir / "hook.py").write_text("import torch\n")

        # Put a regular Python file at the root with no imports
        (proj / "main.py").write_text("print('hello')\n")

        events = project_analyzer.analyze(str(proj), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}

        # torch should NOT be found because all torch imports are in skipped dirs
        assert "ml.pytorch" not in node_ids

    def test_skip_dirs_constant_has_expected_entries(self):
        """Verify SKIP_DIRS contains the key directories."""
        assert ".git" in SKIP_DIRS
        assert "__pycache__" in SKIP_DIRS
        assert "node_modules" in SKIP_DIRS
        assert ".venv" in SKIP_DIRS
        assert "venv" in SKIP_DIRS

    def test_files_outside_skipped_dirs_are_scanned(self, tmp_path, project_analyzer):
        """A .py file at project root should be scanned normally."""
        proj = tmp_path / "proj_normal"
        proj.mkdir()
        (proj / "model.py").write_text("import torch\n")

        events = project_analyzer.analyze(str(proj), user_id="user1")
        node_ids = {nid for ev in events for nid in ev.node_ids}
        assert "ml.pytorch" in node_ids


class TestProjectAnalyzerNotADirectory:
    """Test edge case: path is not a directory."""

    def test_file_path_returns_empty(self, tmp_path, project_analyzer):
        fpath = tmp_path / "somefile.txt"
        fpath.write_text("hello")
        events = project_analyzer.analyze(str(fpath), user_id="user1")
        assert events == []

    def test_nonexistent_path_returns_empty(self, tmp_path, project_analyzer):
        events = project_analyzer.analyze(
            str(tmp_path / "nonexistent"), user_id="user1"
        )
        assert events == []


class TestProjectAnalyzerEventStructure:
    """Test that events have correct structure."""

    def test_event_fields(self, tmp_path, project_analyzer):
        proj = tmp_path / "proj_struct"
        proj.mkdir()
        (proj / "model.py").write_text("import torch\n")

        events = project_analyzer.analyze(str(proj), user_id="user1")
        assert len(events) > 0

        for ev in events:
            assert ev.user_id == "user1"
            assert ev.signal_strength == SignalStrength.WEAK
            assert ev.signal_direction == SignalDirection.KNOWS
            assert ev.evidence_type == "project_scan"
            assert ev.confidence_modifier in (0.3, 0.6, 0.9)
            assert len(ev.node_ids) == 1
