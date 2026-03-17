from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class KnowledgeDomain:
    id: str
    name: str
    description: str = ""


@dataclass(frozen=True)
class KnowledgeNode:
    id: str  # e.g. "ml.transformer"
    domain_id: str  # e.g. "ml"
    name: str  # "Transformer Architecture"
    aliases: tuple[str, ...] = ()
    level: int = 0  # 0=foundational ... 4=research-frontier
    discrimination_power: float = 0.5  # 0-1
    description: str = ""


@dataclass(frozen=True)
class PrerequisiteEdge:
    source_id: str  # prerequisite
    target_id: str  # dependent
    strength: float = 1.0  # 0-1
