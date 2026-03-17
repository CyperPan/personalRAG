"""Scan a project directory to infer tech stack knowledge."""

from __future__ import annotations

import logging
from pathlib import Path

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)

logger = logging.getLogger(__name__)

# Directories to skip during traversal
SKIP_DIRS = frozenset({
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".env",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    ".eggs",
})

# Indicator files that signal a project type and its ecosystem keywords
INDICATOR_FILES: dict[str, list[str]] = {
    "pyproject.toml": ["python"],
    "setup.py": ["python"],
    "setup.cfg": ["python"],
    "requirements.txt": ["python"],
    "package.json": ["javascript", "node.js"],
    "Cargo.toml": ["rust"],
    "go.mod": ["go"],
    "Gemfile": ["ruby"],
    "pom.xml": ["java", "maven"],
    "build.gradle": ["java", "gradle"],
    "CMakeLists.txt": ["c++", "cmake"],
    "Makefile": ["make"],
    "Dockerfile": ["docker", "containerization"],
    "docker-compose.yml": ["docker", "containerization"],
    "docker-compose.yaml": ["docker", "containerization"],
    "terraform.tf": ["terraform", "infrastructure as code"],
    ".travis.yml": ["ci/cd"],
    ".github/workflows": ["ci/cd", "github actions"],
    "Jenkinsfile": ["ci/cd", "jenkins"],
}

# Python import patterns → knowledge keywords
PYTHON_IMPORT_MAP: dict[str, list[str]] = {
    "torch": ["pytorch", "deep learning"],
    "pytorch": ["pytorch", "deep learning"],
    "tensorflow": ["tensorflow", "deep learning"],
    "keras": ["tensorflow", "deep learning"],
    "sklearn": [
        "scikit-learn",
        "machine learning",
        "linear regression",
        "decision tree",
        "svm",
        "clustering",
    ],
    "transformers": ["transformer", "bert", "gpt", "huggingface"],
    "diffusers": ["diffusion"],
    "deepspeed": ["distributed training", "deepspeed"],
    "accelerate": ["distributed training"],
    "pandas": ["pandas", "data analysis"],
    "numpy": ["numpy", "linear algebra"],
    "scipy": ["scipy"],
    "matplotlib": ["matplotlib", "data visualization"],
    "seaborn": ["data visualization"],
    "plotly": ["data visualization"],
    "flask": ["flask", "web development"],
    "django": ["django", "web development"],
    "fastapi": ["fastapi", "web development"],
    "sqlalchemy": ["sql", "orm"],
    "requests": ["http", "web development"],
    "boto3": ["aws", "cloud computing"],
    "google.cloud": ["google cloud", "cloud computing"],
    "azure": ["azure", "cloud computing"],
    "cv2": ["computer vision", "opencv"],
    "PIL": ["computer vision", "image processing"],
    "networkx": ["graph theory"],
    "sympy": ["symbolic math"],
    "pytest": ["testing"],
    "unittest": ["testing"],
    "celery": ["distributed systems", "task queue"],
    "redis": ["redis", "caching"],
    "pyspark": ["spark", "big data"],
}

# Max number of Python files to scan
MAX_PYTHON_FILES = 50

# Max lines to read per file
MAX_LINES_PER_FILE = 200


def _confidence_for_code_volume(file_count: int) -> float:
    """Confidence modifier based on how much code references a topic.

    1 file = 0.3, 5+ = 0.6, 15+ = 0.9
    """
    if file_count >= 15:
        return 0.9
    if file_count >= 5:
        return 0.6
    return 0.3


class ProjectAnalyzer:
    """Scan project files to infer tech stack knowledge."""

    def __init__(self, graph: KnowledgeGraph) -> None:
        self.graph = graph

    def analyze(
        self,
        project_path: str,
        user_id: str,
    ) -> list[ObservationEvent]:
        """Scan project files to infer tech stack knowledge.

        Examines:
        - Indicator files (pyproject.toml, package.json, Cargo.toml, etc.)
        - Dependency declarations in config files
        - Python import statements in source files

        Returns a list of ObservationEvent with WEAK/KNOWS signals.
        """
        root = Path(project_path).resolve()
        if not root.is_dir():
            logger.info("Not a directory: %s", root)
            return []

        # keyword -> file count (how many files reference it)
        keyword_counts: dict[str, int] = {}

        # Step 1: Check indicator files
        self._scan_indicator_files(root, keyword_counts)

        # Step 2: Read dependency files
        self._scan_dependency_files(root, keyword_counts)

        # Step 3: Scan Python source files for imports
        self._scan_python_imports(root, keyword_counts)

        # Convert keyword counts to ObservationEvents
        events: list[ObservationEvent] = []
        for node_id, count in keyword_counts.items():
            confidence = _confidence_for_code_volume(count)
            event = ObservationEvent(
                user_id=user_id,
                node_ids=[node_id],
                signal_strength=SignalStrength.WEAK,
                signal_direction=SignalDirection.KNOWS,
                evidence_type="project_scan",
                raw_excerpt=f"Found {count} reference(s) to {node_id} in project",
                confidence_modifier=confidence,
            )
            events.append(event)

        return events

    def _add_keywords(
        self,
        keywords: list[str],
        counts: dict[str, int],
        weight: int = 1,
    ) -> None:
        """Resolve keyword aliases to node IDs and increment counts."""
        for keyword in keywords:
            node_id = self.graph.resolve_alias(keyword)
            if node_id:
                counts[node_id] = counts.get(node_id, 0) + weight

    def _scan_indicator_files(
        self,
        root: Path,
        counts: dict[str, int],
    ) -> None:
        """Check for indicator files at project root."""
        for filename, keywords in INDICATOR_FILES.items():
            path = root / filename
            if path.exists():
                self._add_keywords(keywords, counts)

    def _scan_dependency_files(
        self,
        root: Path,
        counts: dict[str, int],
    ) -> None:
        """Read dependency declarations from config files."""
        # requirements.txt
        req_file = root / "requirements.txt"
        if req_file.is_file():
            self._parse_requirements_txt(req_file, counts)

        # pyproject.toml (simple scan for dependency names)
        pyproject = root / "pyproject.toml"
        if pyproject.is_file():
            self._parse_pyproject_toml(pyproject, counts)

        # setup.py (simple scan)
        setup_py = root / "setup.py"
        if setup_py.is_file():
            self._parse_generic_python_deps(setup_py, counts)

        # package.json
        package_json = root / "package.json"
        if package_json.is_file():
            self._parse_package_json(package_json, counts)

    def _parse_requirements_txt(
        self,
        path: Path,
        counts: dict[str, int],
    ) -> None:
        """Parse requirements.txt for dependency names."""
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            # Extract package name (before ==, >=, etc.)
            for sep in ("==", ">=", "<=", "!=", "~=", ">", "<", "[", ";"):
                line = line.split(sep)[0]
            pkg = line.strip().lower()
            if pkg:
                self._match_package_to_nodes(pkg, counts)

    def _parse_pyproject_toml(
        self,
        path: Path,
        counts: dict[str, int],
    ) -> None:
        """Simple scan of pyproject.toml for dependency names."""
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        # Simple line-based scan for quoted package names in dependencies
        in_deps = False
        for line in text.splitlines():
            stripped = line.strip()
            if "dependencies" in stripped.lower():
                in_deps = True
                continue
            if in_deps:
                if stripped.startswith("[") and "dependencies" not in stripped.lower():
                    in_deps = False
                    continue
                # Try to extract quoted package name
                if '"' in stripped:
                    # Extract content between first pair of quotes
                    parts = stripped.split('"')
                    if len(parts) >= 2:
                        dep = parts[1].strip()
                        # Remove version specifiers
                        for sep in (">=", "<=", "==", "!=", "~=", ">", "<", "["):
                            dep = dep.split(sep)[0]
                        dep = dep.strip().lower()
                        if dep:
                            self._match_package_to_nodes(dep, counts)

    def _parse_generic_python_deps(
        self,
        path: Path,
        counts: dict[str, int],
    ) -> None:
        """Scan a Python file for known package names."""
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        text_lower = text.lower()
        for pattern, keywords in PYTHON_IMPORT_MAP.items():
            if pattern.lower() in text_lower:
                self._add_keywords(keywords, counts)

    def _parse_package_json(
        self,
        path: Path,
        counts: dict[str, int],
    ) -> None:
        """Scan package.json for dependency names."""
        try:
            import json

            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return

        all_deps: set[str] = set()
        for key in ("dependencies", "devDependencies", "peerDependencies"):
            if key in data and isinstance(data[key], dict):
                all_deps.update(data[key].keys())

        js_package_map: dict[str, list[str]] = {
            "react": ["react"],
            "vue": ["vue"],
            "angular": ["angular"],
            "@angular/core": ["angular"],
            "next": ["next.js", "react"],
            "express": ["express", "node.js"],
            "typescript": ["typescript"],
            "webpack": ["webpack"],
            "vite": ["vite"],
            "tailwindcss": ["css", "tailwind"],
            "d3": ["d3", "data visualization"],
            "tensorflow": ["tensorflow"],
            "@tensorflow/tfjs": ["tensorflow"],
            "three": ["three.js", "3d graphics"],
        }

        for dep in all_deps:
            dep_lower = dep.lower()
            if dep_lower in js_package_map:
                self._add_keywords(js_package_map[dep_lower], counts)
            else:
                # Try resolving directly against the graph
                node_id = self.graph.resolve_alias(dep_lower)
                if node_id:
                    counts[node_id] = counts.get(node_id, 0) + 1

    def _match_package_to_nodes(
        self,
        package_name: str,
        counts: dict[str, int],
    ) -> None:
        """Try to match a Python package name to knowledge graph nodes."""
        # Direct match against import map
        for pattern, keywords in PYTHON_IMPORT_MAP.items():
            if package_name == pattern.lower() or package_name.startswith(
                pattern.lower() + "-"
            ):
                self._add_keywords(keywords, counts)
                return

        # Try resolving directly against graph aliases
        node_id = self.graph.resolve_alias(package_name)
        if node_id:
            counts[node_id] = counts.get(node_id, 0) + 1

    def _scan_python_imports(
        self,
        root: Path,
        counts: dict[str, int],
    ) -> None:
        """Walk project tree and scan Python files for import statements."""
        py_files_scanned = 0

        for py_file in self._walk_python_files(root):
            if py_files_scanned >= MAX_PYTHON_FILES:
                break

            try:
                lines = py_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()[:MAX_LINES_PER_FILE]
            except OSError:
                continue

            py_files_scanned += 1

            for line in lines:
                stripped = line.strip()
                if not (
                    stripped.startswith("import ") or stripped.startswith("from ")
                ):
                    continue

                for pattern, keywords in PYTHON_IMPORT_MAP.items():
                    if pattern in stripped:
                        self._add_keywords(keywords, counts)

    def _walk_python_files(self, root: Path):
        """Yield .py files under root, skipping excluded directories."""
        try:
            entries = sorted(root.iterdir())
        except PermissionError:
            return

        for entry in entries:
            if entry.is_dir():
                if entry.name in SKIP_DIRS:
                    continue
                yield from self._walk_python_files(entry)
            elif entry.is_file() and entry.suffix == ".py":
                yield entry
