"""Bounded workspace-scoped knowledge graph query service."""

from __future__ import annotations

from collections import deque

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import KnowledgeGraphError
from vidscope.knowledge.models import (
    GraphExplorationResult,
    KnowledgeEdgeDTO,
    KnowledgeEvidenceRecord,
    KnowledgeNodeDTO,
    NodeType,
)
from vidscope.knowledge.repository import KnowledgeGraphRepository


class KnowledgeGraphQueryService:
    """Queries workspace-scoped concepts, relationships, bounded subgraphs, and provenance."""

    def __init__(
        self,
        repository: KnowledgeGraphRepository,
        settings: Settings | None = None,
    ) -> None:
        self._repository = repository
        self._settings = settings or get_settings()

    @property
    def max_traversal_depth(self) -> int:
        """Configured upper bound on graph traversal hops."""
        return self._settings.kg_max_traversal_depth

    def search_concepts(
        self,
        *,
        workspace_id: str,
        query: str = "",
        node_type: NodeType | None = None,
        video_id: str | None = None,
        limit: int = 100,
    ) -> list[KnowledgeNodeDTO]:
        """Search canonical entities/concepts within `workspace_id`."""
        return self._repository.search_nodes(
            workspace_id=workspace_id,
            query=query,
            node_type=node_type,
            video_id=video_id,
            limit=limit,
        )

    def get_supporting_evidence(
        self,
        *,
        workspace_id: str,
        concept_or_node_id: str,
    ) -> tuple[KnowledgeNodeDTO, list[KnowledgeEvidenceRecord]]:
        """Retrieve a canonical node and all verified transcript excerpts supporting it."""
        node = self._repository.get_node(
            workspace_id=workspace_id,
            node_id_or_name=concept_or_node_id,
        )
        if node is None:
            raise KnowledgeGraphError(
                f"Concept '{concept_or_node_id}' was not found in the active workspace."
            )
        return node, list(node.evidence)

    def get_relationship_evidence(
        self,
        *,
        workspace_id: str,
        edge_id: str,
    ) -> tuple[KnowledgeEdgeDTO, list[KnowledgeEvidenceRecord]]:
        """Retrieve an edge and its underlying transcript evidence segments."""
        edge = self._repository.get_edge(workspace_id=workspace_id, edge_id=edge_id)
        if edge is None:
            raise KnowledgeGraphError(
                f"Relationship '{edge_id}' was not found in the active workspace."
            )
        return edge, list(edge.evidence)

    def find_shared_concepts(
        self,
        *,
        workspace_id: str,
        video_ids: list[str] | None = None,
        min_videos: int = 2,
    ) -> list[KnowledgeNodeDTO]:
        """Find concepts evidenced across multiple videos in `workspace_id`."""
        return self._repository.get_shared_nodes(
            workspace_id=workspace_id,
            video_ids=video_ids,
            min_videos=min_videos,
        )

    def find_unique_concepts(
        self,
        *,
        workspace_id: str,
        video_id: str,
    ) -> list[KnowledgeNodeDTO]:
        """Find concepts appearing exclusively in `video_id` within `workspace_id`."""
        return self._repository.get_unique_nodes_for_video(
            workspace_id=workspace_id,
            video_id=video_id,
        )

    def explore_concept(
        self,
        *,
        workspace_id: str,
        concept_or_node_id: str,
        depth: int = 1,
        max_nodes: int = 50,
    ) -> GraphExplorationResult:
        """Bounded breadth-first exploration around a node, clamped to `kg_max_traversal_depth`."""
        if depth < 1:
            raise KnowledgeGraphError("Traversal depth must be at least 1.")

        max_allowed = self.max_traversal_depth
        effective_depth = min(depth, max_allowed)
        notes: list[str] = []
        if depth > max_allowed:
            notes.append(
                f"Requested depth {depth} was clamped to safe maximum traversal depth {max_allowed}."
            )

        center = self._repository.get_node(
            workspace_id=workspace_id,
            node_id_or_name=concept_or_node_id,
        )
        if center is None:
            raise KnowledgeGraphError(
                f"Concept '{concept_or_node_id}' was not found in the active workspace."
            )

        visited_nodes: dict[str, KnowledgeNodeDTO] = {center.id: center}
        collected_edges: dict[str, KnowledgeEdgeDTO] = {}
        frontier: deque[tuple[str, int]] = deque([(center.id, 0)])
        expanded: set[str] = set()

        while frontier:
            # Expand one depth frontier together to keep DB queries bounded.
            layer_ids: list[str] = []
            current_depth = frontier[0][1]
            if current_depth >= effective_depth:
                break
            while frontier and frontier[0][1] == current_depth:
                nid, _ = frontier.popleft()
                if nid not in expanded:
                    expanded.add(nid)
                    layer_ids.append(nid)

            if not layer_ids:
                continue

            incident = self._repository.get_incident_edges(
                workspace_id=workspace_id,
                node_ids=layer_ids,
            )
            neighbor_ids_to_fetch: list[str] = []
            for edge in incident:
                collected_edges[edge.id] = edge
                for endpoint_id in (edge.source_node_id, edge.target_node_id):
                    if endpoint_id not in visited_nodes and endpoint_id not in neighbor_ids_to_fetch:
                        if len(visited_nodes) + len(neighbor_ids_to_fetch) >= max_nodes:
                            notes.append(f"Graph exploration capped at {max_nodes} nodes for responsiveness.")
                            break
                        neighbor_ids_to_fetch.append(endpoint_id)

            if neighbor_ids_to_fetch:
                hydrated = self._repository.get_nodes_by_ids(
                    workspace_id=workspace_id,
                    node_ids=neighbor_ids_to_fetch,
                )
                for n_dto in hydrated:
                    visited_nodes[n_dto.id] = n_dto
                    frontier.append((n_dto.id, current_depth + 1))

        # Keep only edges whose both endpoints are in our bounded visited node set.
        bounded_edges = [
            e
            for e in collected_edges.values()
            if e.source_node_id in visited_nodes and e.target_node_id in visited_nodes
        ]
        bounded_edges.sort(key=lambda e: (e.source_name, e.relationship_type, e.target_name))

        return GraphExplorationResult(
            workspace_id=workspace_id,
            center_node=center,
            depth_explored=effective_depth,
            max_depth_limit=max_allowed,
            nodes=list(visited_nodes.values()),
            edges=bounded_edges,
            notes=notes,
        )

    def find_related_concepts(
        self,
        *,
        workspace_id: str,
        concept_or_node_id: str,
        depth: int = 1,
    ) -> tuple[list[KnowledgeNodeDTO], list[KnowledgeEdgeDTO]]:
        """Return related nodes (excluding center node) and connecting edges within `depth` hops."""
        exploration = self.explore_concept(
            workspace_id=workspace_id,
            concept_or_node_id=concept_or_node_id,
            depth=depth,
        )
        related = [n for n in exploration.nodes if n.id != exploration.center_node.id]
        return related, exploration.edges

    def find_relationships_between(
        self,
        *,
        workspace_id: str,
        concept_a: str,
        concept_b: str,
        max_depth: int | None = None,
    ) -> list[KnowledgeEdgeDTO]:
        """Find direct or multi-hop connecting edges between two workspace concepts within safe depth."""
        node_a = self._repository.get_node(workspace_id=workspace_id, node_id_or_name=concept_a)
        node_b = self._repository.get_node(workspace_id=workspace_id, node_id_or_name=concept_b)
        if node_a is None or node_b is None:
            raise KnowledgeGraphError(
                "One or both concepts were not found in the active workspace."
            )

        depth_limit = min(max_depth or self.max_traversal_depth, self.max_traversal_depth)
        exploration = self.explore_concept(
            workspace_id=workspace_id,
            concept_or_node_id=node_a.id,
            depth=depth_limit,
        )

        # Direct edges first
        direct = [
            e
            for e in exploration.edges
            if {e.source_node_id, e.target_node_id} == {node_a.id, node_b.id}
        ]
        if direct:
            return direct

        # Bounded BFS shortest-path reconstruction up to `depth_limit`
        adj: dict[str, list[tuple[str, KnowledgeEdgeDTO]]] = {}
        for edge in exploration.edges:
            adj.setdefault(edge.source_node_id, []).append((edge.target_node_id, edge))
            adj.setdefault(edge.target_node_id, []).append((edge.source_node_id, edge))

        queue: deque[tuple[str, list[KnowledgeEdgeDTO]]] = deque([(node_a.id, [])])
        seen: set[str] = {node_a.id}
        while queue:
            curr, path = queue.popleft()
            if len(path) >= depth_limit:
                continue
            for nxt, edge in adj.get(curr, []):
                new_path = path + [edge]
                if nxt == node_b.id:
                    return new_path
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, new_path))
        return []
