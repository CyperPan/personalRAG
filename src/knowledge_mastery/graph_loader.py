"""Load knowledge graph definitions from YAML files."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import yaml

from knowledge_mastery.models.graph import (
    KnowledgeDomain,
    KnowledgeNode,
    PrerequisiteEdge,
)


class KnowledgeGraph:
    """In-memory knowledge graph backed by a networkx DAG."""

    def __init__(self) -> None:
        self.dag = nx.DiGraph()
        self.domains: dict[str, KnowledgeDomain] = {}
        self.nodes: dict[str, KnowledgeNode] = {}
        self._alias_index: dict[str, str] = {}  # lowercase alias -> node_id

    def load_yaml(self, path: str | Path) -> None:
        """Load a single domain YAML file into the graph."""
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f)

        domain_data = data["domain"]
        domain = KnowledgeDomain(
            id=domain_data["id"],
            name=domain_data["name"],
            description=domain_data.get("description", ""),
        )
        self.domains[domain.id] = domain

        for node_data in data.get("nodes", []):
            aliases = tuple(node_data.get("aliases", []))
            node = KnowledgeNode(
                id=node_data["id"],
                domain_id=domain.id,
                name=node_data["name"],
                aliases=aliases,
                level=node_data.get("level", 0),
                discrimination_power=node_data.get("discrimination_power", 0.5),
                description=node_data.get("description", ""),
            )
            self.nodes[node.id] = node
            self.dag.add_node(node.id)

            # Build alias index
            self._alias_index[node.name.lower()] = node.id
            for alias in aliases:
                self._alias_index[alias.lower()] = node.id

        for edge_data in data.get("edges", []):
            edge = PrerequisiteEdge(
                source_id=edge_data["source"],
                target_id=edge_data["target"],
                strength=edge_data.get("strength", 1.0),
            )
            self.dag.add_edge(edge.source_id, edge.target_id, strength=edge.strength)

        if not nx.is_directed_acyclic_graph(self.dag):
            raise ValueError(f"Graph has cycles after loading {path}")

    def load_directory(self, directory: str | Path) -> None:
        """Load all YAML files in a directory."""
        directory = Path(directory)
        for yaml_file in sorted(directory.glob("*.yaml")):
            self.load_yaml(yaml_file)

    def resolve_alias(self, text: str) -> str | None:
        """Try to match text to a node ID via alias index."""
        return self._alias_index.get(text.lower())

    def find_matching_nodes(self, text: str) -> list[str]:
        """Find all node IDs whose name or alias appears in the text."""
        text_lower = text.lower()
        matches = []
        for alias, node_id in self._alias_index.items():
            if alias in text_lower and node_id not in matches:
                matches.append(node_id)
        return matches

    def prerequisites_of(self, node_id: str) -> list[tuple[str, float]]:
        """Return [(prereq_id, strength)] for a node."""
        return [
            (pred, self.dag.edges[pred, node_id].get("strength", 1.0))
            for pred in self.dag.predecessors(node_id)
        ]

    def dependents_of(self, node_id: str) -> list[tuple[str, float]]:
        """Return [(dependent_id, strength)] for a node."""
        return [
            (succ, self.dag.edges[node_id, succ].get("strength", 1.0))
            for succ in self.dag.successors(node_id)
        ]

    def transitive_dependents(self, node_id: str) -> set[str]:
        """All nodes reachable downstream from node_id."""
        return nx.descendants(self.dag, node_id)

    def shortest_path(self, source: str, target: str) -> list[str] | None:
        """Shortest path in the DAG from source to target."""
        try:
            return nx.shortest_path(self.dag, source, target)
        except nx.NetworkXNoPath:
            return None
