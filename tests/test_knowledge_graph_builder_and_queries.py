"""Unit tests for KnowledgeGraphBuilder idempotency/resumability and KnowledgeGraphQueryService bounds."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from vidscope.answering.models import EvidenceItem
from vidscope.core.config import Settings
from vidscope.core.exceptions import GenerationQuotaExhaustedError, KnowledgeGraphError
from vidscope.knowledge.extractor import KnowledgeExtractionService
from vidscope.knowledge.graph_builder import KnowledgeGraphBuilder
from vidscope.knowledge.models import (
    ConfidenceLabel,
    KnowledgeEdgeDTO,
    KnowledgeEvidenceRecord,
    KnowledgeNodeDTO,
    NodeType,
    ProvenanceType,
)
from vidscope.knowledge.prompts import (
    LLMExtractedEdgePayload,
    LLMExtractedNodePayload,
    LLMKnowledgeExtractionPayload,
)
from vidscope.knowledge.queries import KnowledgeGraphQueryService
from vidscope.knowledge.entity_resolution import ExistingNodeCandidate, normalize_surface_name


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        google_api_key="AIzaFakeKeyUnitGraphTest",
        kg_extraction_batch_segments=2,
        kg_max_segments_per_run=10,
        kg_max_traversal_depth=2,
    )


def _ev(seg_id: int, text: str, vid_id: str = "v1") -> EvidenceItem:
    return EvidenceItem(
        evidence_id=f"E{seg_id}",
        segment_id=seg_id,
        video_id=vid_id,
        workspace_id="ws-1",
        youtube_id="aircAruvnKk",
        video_title=f"Video {vid_id}",
        channel="3Blue1Brown",
        cleaned_text=text,
        start_sec=float(seg_id * 10),
        end_sec=float(seg_id * 10 + 5),
        score=1.0,
        semantic_score=None,
        keyword_score=None,
        semantic_rank=None,
        keyword_rank=None,
        rrf_score=None,
        match_source="transcript_segment",
        inclusion_reason="test",
        timestamp_label="00:10",
        timestamp_url=f"https://youtu.be/aircAruvnKk?t={seg_id * 10}",
    )


class InMemoryKGRepository:
    """Deterministic in-memory mock repository for testing builder & bounded traversal."""

    def __init__(self, segments: list[EvidenceItem]) -> None:
        self._segments = segments
        self.checkpoints: dict[int, tuple[str, str]] = {}
        self.nodes: dict[str, dict] = {}
        self.node_by_key: dict[tuple[str, str, NodeType], str] = {}
        self.edges: dict[str, dict] = {}
        self.edge_keys: set[tuple[str, str, str, str]] = set()
        self.node_evidence: dict[str, list[KnowledgeEvidenceRecord]] = {}
        self.edge_evidence: dict[str, list[KnowledgeEvidenceRecord]] = {}
        self.seen_node_ev: set[tuple[str, int, str]] = set()
        self.seen_edge_ev: set[tuple[str, int, str]] = set()

    def fetch_segments_for_extraction(self, *, workspace_id: str, video_ids=None, limit: int = 48, force_reprocess: bool = False):
        items = []
        skipped = 0
        for s in self._segments:
            if s.workspace_id != workspace_id:
                continue
            h = f"hash-{s.segment_id}"
            cp = self.checkpoints.get(s.segment_id)
            if not force_reprocess and cp == ("completed", h):
                skipped += 1
                continue
            items.append((s, h))
            if len(items) >= limit:
                break
        return items, skipped

    def list_existing_node_candidates(self, workspace_id: str):
        return {
            (rec["canonical_key"], rec["node_type"]): ExistingNodeCandidate(
                canonical_key=rec["canonical_key"],
                canonical_name=rec["canonical_name"],
                node_type=rec["node_type"],
                description=rec["description"],
            )
            for rec in self.nodes.values()
            if rec["workspace_id"] == workspace_id
        }

    def upsert_node(self, *, workspace_id: str, canonical_key: str, canonical_name: str, node_type: NodeType, surface_form: str, description: str | None = None) -> str:
        k = (workspace_id, canonical_key, node_type)
        if k in self.node_by_key:
            nid = self.node_by_key[k]
            if surface_form not in self.nodes[nid]["surface_forms"]:
                self.nodes[nid]["surface_forms"].append(surface_form)
            return nid
        nid = f"n-{len(self.nodes) + 1}"
        self.node_by_key[k] = nid
        self.nodes[nid] = {
            "id": nid,
            "workspace_id": workspace_id,
            "canonical_key": canonical_key,
            "canonical_name": canonical_name,
            "node_type": node_type,
            "description": description,
            "surface_forms": [canonical_name] + ([surface_form] if surface_form != canonical_name else []),
        }
        return nid

    def upsert_edge(self, *, workspace_id: str, source_node_id: str, target_node_id: str, relationship_type: str, relationship_description: str, confidence_label: ConfidenceLabel, extraction_method: ProvenanceType) -> str:
        k = (source_node_id, target_node_id, relationship_type, extraction_method.value)
        for eid, edge in self.edges.items():
            if (
                edge["source_node_id"],
                edge["target_node_id"],
                edge["relationship_type"],
                edge["extraction_method"].value,
            ) == k:
                return eid
        eid = f"e-{len(self.edges) + 1}"
        self.edges[eid] = {
            "id": eid,
            "workspace_id": workspace_id,
            "source_node_id": source_node_id,
            "target_node_id": target_node_id,
            "relationship_type": relationship_type,
            "relationship_description": relationship_description,
            "confidence_label": confidence_label,
            "extraction_method": extraction_method,
        }
        return eid

    def attach_evidence(self, *, workspace_id: str, evidence: KnowledgeEvidenceRecord, node_id=None, edge_id=None) -> bool:
        if node_id is not None:
            sig = (node_id, evidence.segment_id, evidence.evidence_type.value)
            if sig in self.seen_node_ev:
                return False
            self.seen_node_ev.add(sig)
            self.node_evidence.setdefault(node_id, []).append(evidence)
            return True
        sig = (edge_id, evidence.segment_id, evidence.evidence_type.value)
        if sig in self.seen_edge_ev:
            return False
        self.seen_edge_ev.add(sig)
        self.edge_evidence.setdefault(edge_id, []).append(evidence)
        return True

    def record_checkpoints(self, *, workspace_id: str, items, status: str, error_message=None) -> None:
        for ev, h in items:
            self.checkpoints[ev.segment_id] = (status, h)

    def _dto_node(self, nid: str) -> KnowledgeNodeDTO:
        rec = self.nodes[nid]
        evs = self.node_evidence.get(nid, [])
        return KnowledgeNodeDTO(
            id=nid,
            workspace_id=rec["workspace_id"],
            canonical_key=rec["canonical_key"],
            canonical_name=rec["canonical_name"],
            node_type=rec["node_type"],
            description=rec["description"],
            surface_forms=list(rec["surface_forms"]),
            supporting_video_ids=list(dict.fromkeys(e.video_id for e in evs)),
            supporting_video_titles=list(dict.fromkeys(e.video_title for e in evs)),
            evidence_count=len(evs),
            evidence=evs,
        )

    def _dto_edge(self, eid: str) -> KnowledgeEdgeDTO:
        e = self.edges[eid]
        src = self.nodes[e["source_node_id"]]
        tgt = self.nodes[e["target_node_id"]]
        evs = self.edge_evidence.get(eid, [])
        return KnowledgeEdgeDTO(
            id=eid,
            workspace_id=e["workspace_id"],
            source_node_id=e["source_node_id"],
            source_name=src["canonical_name"],
            source_type=src["node_type"],
            target_node_id=e["target_node_id"],
            target_name=tgt["canonical_name"],
            target_type=tgt["node_type"],
            relationship_type=e["relationship_type"],
            relationship_description=e["relationship_description"],
            confidence_label=e["confidence_label"],
            extraction_method=e["extraction_method"],
            evidence_count=len(evs),
            evidence=evs,
        )

    def get_node(self, *, workspace_id: str, node_id_or_name: str):
        if node_id_or_name in self.nodes:
            return self._dto_node(node_id_or_name)
        key = normalize_surface_name(node_id_or_name)
        for nid, rec in self.nodes.items():
            if rec["workspace_id"] == workspace_id and rec["canonical_key"] == key:
                return self._dto_node(nid)
        return None

    def get_incident_edges(self, *, workspace_id: str, node_ids):
        nset = set(node_ids)
        return [
            self._dto_edge(eid)
            for eid, e in self.edges.items()
            if e["workspace_id"] == workspace_id
            and (e["source_node_id"] in nset or e["target_node_id"] in nset)
        ]

    def get_nodes_by_ids(self, *, workspace_id: str, node_ids):
        return [self._dto_node(nid) for nid in node_ids if nid in self.nodes]

    def get_edge(self, *, workspace_id: str, edge_id: str):
        return self._dto_edge(edge_id) if edge_id in self.edges else None


def test_builder_is_idempotent_resumable_on_quota_and_skips_cached_segments() -> None:
    repo = InMemoryKGRepository([
        _ev(1, "Weights connect layers.", "v1"),
        _ev(2, "Gradient descent updates weights.", "v1"),
        _ev(3, "Chain rule computes derivatives.", "v2"),
        _ev(4, "Cost measures error.", "v2"),
    ])

    call_idx = 0

    class SequencedLLM:
        def generate_structured(self, prompt: str, *, response_model, system_instruction: str, temperature=None):
            nonlocal call_idx
            call_idx += 1
            if call_idx == 1:
                return LLMKnowledgeExtractionPayload(
                    nodes=[
                        LLMExtractedNodePayload(
                            surface_name="Weight",
                            node_type="technical_term",
                            description="Parameter between neurons.",
                            evidence_id="E1",
                            evidence_type="explicit",
                        ),
                        LLMExtractedNodePayload(
                            surface_name="Gradient Descent",
                            node_type="method",
                            description="Optimization algorithm.",
                            evidence_id="E2",
                            evidence_type="explicit",
                        ),
                    ],
                    relationships=[
                        LLMExtractedEdgePayload(
                            source_name="Gradient Descent",
                            source_type="method",
                            target_name="Weight",
                            target_type="technical_term",
                            relationship_type="updates",
                            relationship_description="Gradient descent updates weights.",
                            confidence_label="high",
                            extraction_method="explicit",
                            evidence_id="E2",
                        )
                    ],
                )
            if call_idx == 2:
                # Simulate daily quota hit on batch 2 after batch 1 succeeded cleanly!
                raise GenerationQuotaExhaustedError("Daily quota exhausted", hint="Retry after cooldown.")
            return LLMKnowledgeExtractionPayload(
                nodes=[
                    LLMExtractedNodePayload(
                        surface_name="Chain Rule",
                        node_type="method",
                        description="Derivative rule.",
                        evidence_id="E1",
                        evidence_type="explicit",
                    )
                ],
                relationships=[],
            )

    llm = SequencedLLM()
    extractor = KnowledgeExtractionService(llm_client=llm, settings=_settings())
    builder = KnowledgeGraphBuilder(repository=repo, extractor=extractor, settings=_settings())

    # Run 1: batch 1 commits & checkpoints segments 1-2; batch 2 stops cleanly on daily quota
    summary1 = builder.build(workspace_id="ws-1")
    assert summary1.processed_segments == 2
    assert summary1.failed_segments == 2
    assert summary1.error_category == "GenerationQuotaExhaustedError"
    assert len(repo.nodes) == 2

    # Run 2 (resumed after quota resets): skips already-completed segments 1-2 cleanly and completes 3-4!
    summary2 = builder.build(workspace_id="ws-1")
    assert summary2.skipped_cached_segments == 2
    assert summary2.processed_segments == 2
    assert summary2.error_category is None
    assert len(repo.nodes) == 3

    # Run 3 (idempotent re-run): skips all 4 segments with ZERO LLM calls!
    prev_calls = call_idx
    summary3 = builder.build(workspace_id="ws-1")
    assert summary3.skipped_cached_segments == 4
    assert summary3.total_candidate_segments == 0
    assert call_idx == prev_calls


def test_query_service_clamps_traversal_depth_and_finds_paths() -> None:
    repo = InMemoryKGRepository([_ev(1, "A -> B -> C -> D")])
    ev = KnowledgeEvidenceRecord(
        workspace_id="ws-1",
        video_id="v1",
        video_title="Ch1",
        segment_id=1,
        start_sec=10.0,
        end_sec=15.0,
        excerpt="A connects B connects C connects D.",
        evidence_type=ProvenanceType.EXPLICIT,
    )
    a = repo.upsert_node(workspace_id="ws-1", canonical_key="a", canonical_name="A", node_type=NodeType.CONCEPT, surface_form="A")
    b = repo.upsert_node(workspace_id="ws-1", canonical_key="b", canonical_name="B", node_type=NodeType.CONCEPT, surface_form="B")
    c = repo.upsert_node(workspace_id="ws-1", canonical_key="c", canonical_name="C", node_type=NodeType.CONCEPT, surface_form="C")
    d = repo.upsert_node(workspace_id="ws-1", canonical_key="d", canonical_name="D", node_type=NodeType.CONCEPT, surface_form="D")
    for nid in (a, b, c, d):
        repo.attach_evidence(workspace_id="ws-1", node_id=nid, evidence=ev)
    e1 = repo.upsert_edge(workspace_id="ws-1", source_node_id=a, target_node_id=b, relationship_type="links", relationship_description="A->B", confidence_label=ConfidenceLabel.HIGH, extraction_method=ProvenanceType.EXPLICIT)
    e2 = repo.upsert_edge(workspace_id="ws-1", source_node_id=b, target_node_id=c, relationship_type="links", relationship_description="B->C", confidence_label=ConfidenceLabel.HIGH, extraction_method=ProvenanceType.EXPLICIT)
    e3 = repo.upsert_edge(workspace_id="ws-1", source_node_id=c, target_node_id=d, relationship_type="links", relationship_description="C->D", confidence_label=ConfidenceLabel.HIGH, extraction_method=ProvenanceType.EXPLICIT)
    for eid in (e1, e2, e3):
        repo.attach_evidence(workspace_id="ws-1", edge_id=eid, evidence=ev)

    qsvc = KnowledgeGraphQueryService(repo, settings=_settings())  # kg_max_traversal_depth=2
    exp = qsvc.explore_concept(workspace_id="ws-1", concept_or_node_id="A", depth=99)
    assert exp.depth_explored == 2
    assert any("clamped" in note for note in exp.notes)
    # A->B->C reachable within depth 2; D at hop 3 is excluded by safe depth clamp
    names = {n.canonical_name for n in exp.nodes}
    assert {"A", "B", "C"}.issubset(names)
    assert "D" not in names

    path = qsvc.find_relationships_between(workspace_id="ws-1", concept_a="A", concept_b="C", max_depth=2)
    assert [edge.relationship_description for edge in path] == ["A->B", "B->C"]

    with pytest.raises(KnowledgeGraphError):
        qsvc.explore_concept(workspace_id="ws-1", concept_or_node_id="Missing")
