"""Detects code in user messages and infers knowledge from imports/keywords."""

from __future__ import annotations

import re

from knowledge_mastery.graph_loader import KnowledgeGraph
from knowledge_mastery.models.events import (
    ObservationEvent,
    SignalDirection,
    SignalStrength,
)

# Mapping from code patterns to knowledge node IDs
_CODE_KEYWORD_MAP: list[tuple[re.Pattern, str]] = [
    # PyTorch core
    (re.compile(r"(?:import\s+torch|from\s+torch\b)"), "ml.pytorch"),
    # Transformer / Attention
    (re.compile(r"\bnn\.Transformer\b"), "ml.transformer"),
    (re.compile(r"\bnn\.MultiheadAttention\b"), "ml.attention"),
    (re.compile(r"\bnn\.TransformerEncoder\b"), "ml.transformer"),
    (re.compile(r"\bnn\.TransformerDecoder\b"), "ml.transformer"),
    # CNN
    (re.compile(r"\bnn\.Conv[123]d\b"), "ml.cnn"),
    # RNN / LSTM / GRU
    (re.compile(r"\bnn\.LSTM\b"), "ml.rnn"),
    (re.compile(r"\bnn\.GRU\b"), "ml.rnn"),
    (re.compile(r"\bnn\.RNN\b"), "ml.rnn"),
    # sklearn
    (re.compile(r"(?:import\s+sklearn|from\s+sklearn\b)"), "ml.logistic_regression"),
    (re.compile(r"from\s+sklearn\.tree\b"), "ml.decision_tree"),
    (re.compile(r"from\s+sklearn\.ensemble\b"), "ml.decision_tree"),
    (re.compile(r"from\s+sklearn\.linear_model\b"), "ml.linear_regression"),
    (re.compile(r"from\s+sklearn\.svm\b"), "ml.svm"),
    (re.compile(r"from\s+sklearn\.cluster\b"), "ml.clustering"),
    (re.compile(r"from\s+sklearn\.neural_network\b"), "ml.neural_network"),
    # numpy / pandas -> ml.python
    (re.compile(r"(?:import\s+numpy|from\s+numpy\b)"), "ml.python"),
    (re.compile(r"(?:import\s+pandas|from\s+pandas\b)"), "ml.python"),
    # Distributed training
    (re.compile(r"(?:torch\.distributed|from\s+torch\.distributed\b)"), "ml.distributed_training"),
    (re.compile(r"(?:import\s+deepspeed|from\s+deepspeed\b)"), "ml.distributed_training"),
    (re.compile(r"\bFSDP\b"), "ml.distributed_training"),
    (re.compile(r"FullyShardedDataParallel"), "ml.distributed_training"),
    # Quantization
    (re.compile(r"\bquantize\b"), "ml.quantization"),
    (re.compile(r"(?:import\s+bitsandbytes|from\s+bitsandbytes\b)"), "ml.quantization"),
    (re.compile(r"\bGPTQ\b"), "ml.quantization"),
    (re.compile(r"\bAWQ\b"), "ml.quantization"),
]

# Patterns to detect code blocks
_CODE_BLOCK_PATTERN = re.compile(r"```[\s\S]*?```")
_INDENTED_CODE_PATTERN = re.compile(r"(?:^|\n)((?:    |\t).+(?:\n(?:    |\t).+)*)", re.MULTILINE)


def _extract_code_blocks(text: str) -> list[str]:
    """Extract code from fenced code blocks and indented blocks."""
    blocks: list[str] = []

    # Fenced code blocks (``` ... ```)
    for match in _CODE_BLOCK_PATTERN.finditer(text):
        block = match.group(0)
        # Strip the ``` markers and optional language tag
        lines = block.split("\n")
        if len(lines) >= 2:
            inner = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
            blocks.append(inner)

    # Indented code blocks (4 spaces or tab)
    for match in _INDENTED_CODE_PATTERN.finditer(text):
        blocks.append(match.group(1))

    return blocks


class CodeWritingDetector:
    """Detects code in user messages and infers knowledge from imports/keywords."""

    def detect(
        self,
        user_id: str,
        text: str,
        role: str,
        graph: KnowledgeGraph,
    ) -> list[ObservationEvent]:
        # Only analyse user messages
        if role != "user":
            return []

        code_blocks = _extract_code_blocks(text)
        if not code_blocks:
            return []

        # Scan all code blocks for keyword matches
        matched_node_ids: dict[str, str] = {}  # node_id -> first matching excerpt
        for block in code_blocks:
            for pattern, node_id in _CODE_KEYWORD_MAP:
                if pattern.search(block) and node_id not in matched_node_ids:
                    # Only include if the node actually exists in the graph
                    if node_id in graph.nodes:
                        matched_node_ids[node_id] = block[:100]
                    else:
                        # Try alias resolution as fallback
                        resolved = graph.resolve_alias(node_id)
                        if resolved:
                            matched_node_ids[resolved] = block[:100]

        if not matched_node_ids:
            return []

        events: list[ObservationEvent] = []
        for node_id, excerpt in matched_node_ids.items():
            events.append(ObservationEvent(
                user_id=user_id,
                node_ids=[node_id],
                signal_strength=SignalStrength.WEAK,
                signal_direction=SignalDirection.KNOWS,
                evidence_type="code_writing",
                raw_excerpt=excerpt,
                confidence_modifier=0.6,
            ))

        return events
