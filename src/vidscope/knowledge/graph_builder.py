"""Incremental, idempotent, quota-safe workspace knowledge graph construction."""

from __future__ import annotations

from collections.abc import Sequence

from vidscope.core.config import Settings, get_settings
from vidscope.core.logging import get_logger
from vidscope.knowledge.entity_resolution import EntityResolver, ExistingNodeCandidate
from vidscope.knowledge.extractor import KnowledgeExtractionService
from vidscope.knowledge.models import (
    GraphBuildSummary,
    NodeType,
    ResolutionMergeRecord,
)
from vidscope.knowledge.repository import KnowledgeGraphRepository

logger = get_logger("knowledge.graph_builder")


class KnowledgeGraphBuilder:
    """Builds and incrementally updates a workspace knowledge graph with resumable checkpoints."""

    def __init__(
        self,
        *,
        repository: KnowledgeGraphRepository,
        extractor: KnowledgeExtractionService,
        resolver: EntityResolver | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._repository = repository
        self._extractor = extractor
        self._resolver = resolver or EntityResolver()
        self._settings = settings or get_settings()

    def build(
        self,
        *,
        workspace_id: str,
        video_ids: Sequence[str] | None = None,
        max_segments: int | None = None,
        batch_size: int | None = None,
        force_reprocess: bool = False,
    ) -> GraphBuildSummary:
        """Extract, canonicalize, and persist knowledge nodes/edges/evidence idempotently."""
        segment_limit = max_segments or self._settings.kg_max_segments_per_run
        effective_batch = max(1, batch_size or self._settings.kg_extraction_batch_segments)

        candidates, skipped_cached = self._repository.fetch_segments_for_extraction(
            workspace_id=workspace_id,
            video_ids=video_ids,
            limit=segment_limit,
            force_reprocess=force_reprocess,
        )

        if not candidates:
            return GraphBuildSummary(
                workspace_id=workspace_id,
                total_candidate_segments=0,
                processed_segments=0,
                skipped_cached_segments=skipped_cached,
                failed_segments=0,
                nodes_created_or_updated=0,
                edges_created_or_updated=0,
                evidence_attached=0,
            )

        existing_map = self._repository.list_existing_node_candidates(workspace_id)
        resolved_node_ids: dict[tuple[str, NodeType], str] = {}
        touched_nodes: set[str] = set()
        touched_edges: set[str] = set()
        evidence_attached = 0
        rejected_total = 0
        processed_count = 0
        failed_count = 0
        merge_records: list[ResolutionMergeRecord] = []
        error_category: str | None = None
        error_message: str | None = None

        def _resolve_and_upsert_node(
            surface_name: str,
            node_type: NodeType,
            *,
            context_text: str,
            description: str | None = None,
        ) -> str:
            merge_rec = self._resolver.resolve(
                surface_name,
                node_type,
                existing_nodes=existing_map,
                context_text=context_text,
            )
            merge_records.append(merge_rec)
            key_tuple = (merge_rec.canonical_key, node_type)
            node_id = resolved_node_ids.get(key_tuple)
            if node_id is None or description:
                node_id = self._repository.upsert_node(
                    workspace_id=workspace_id,
                    canonical_key=merge_rec.canonical_key,
                    canonical_name=merge_rec.canonical_name,
                    node_type=node_type,
                    surface_form=merge_rec.surface_name,
                    description=description,
                )
                resolved_node_ids[key_tuple] = node_id
                existing_map[key_tuple] = ExistingNodeCandidate(
                    canonical_key=merge_rec.canonical_key,
                    canonical_name=merge_rec.canonical_name,
                    node_type=node_type,
                    description=description,
                )
            touched_nodes.add(node_id)
            return node_id

        for start in range(0, len(candidates), effective_batch):
            chunk = candidates[start : start + effective_batch]
            chunk_items = []
            for local_idx, (item, _) in enumerate(chunk, start=1):
                # Re-number E1..En cleanly per extraction request.
                chunk_items.append(
                    type(item)(
                        evidence_id=f"E{local_idx}",
                        segment_id=item.segment_id,
                        video_id=item.video_id,
                        workspace_id=item.workspace_id,
                        youtube_id=item.youtube_id,
                        video_title=item.video_title,
                        channel=item.channel,
                        cleaned_text=item.cleaned_text,
                        start_sec=item.start_sec,
                        end_sec=item.end_sec,
                        score=item.score,
                        semantic_score=item.semantic_score,
                        keyword_score=item.keyword_score,
                        semantic_rank=item.semantic_rank,
                        keyword_rank=item.keyword_rank,
                        rrf_score=item.rrf_score,
                        match_source=item.match_source,
                        inclusion_reason=item.inclusion_reason,
                        timestamp_label=item.timestamp_label,
                        timestamp_url=item.timestamp_url,
                    )
                )

            batch_result = self._extractor.extract_from_evidence(
                chunk_items,
                workspace_id=workspace_id,
            )

            if batch_result.error_category is not None:
                error_category = batch_result.error_category
                error_message = batch_result.error_message
                self._repository.record_checkpoints(
                    workspace_id=workspace_id,
                    items=chunk,
                    status="failed",
                    error_message=error_message,
                )
                failed_count += len(chunk)
                logger.warning(
                    "Stopping KG extraction batch safely (%s); %s prior segments preserved.",
                    error_category,
                    processed_count,
                )
                break

            rejected_total += len(batch_result.rejected_references)

            for node_cand in batch_result.nodes:
                ctx = f"{node_cand.context_hint} {node_cand.evidence.excerpt}"
                node_id = _resolve_and_upsert_node(
                    node_cand.surface_name,
                    node_cand.node_type,
                    context_text=ctx,
                    description=node_cand.description,
                )
                if self._repository.attach_evidence(
                    workspace_id=workspace_id,
                    node_id=node_id,
                    evidence=node_cand.evidence,
                ):
                    evidence_attached += 1

            for edge_cand in batch_result.edges:
                src_id = _resolve_and_upsert_node(
                    edge_cand.source_name,
                    edge_cand.source_type,
                    context_text=edge_cand.evidence.excerpt,
                )
                tgt_id = _resolve_and_upsert_node(
                    edge_cand.target_name,
                    edge_cand.target_type,
                    context_text=edge_cand.evidence.excerpt,
                )
                if src_id == tgt_id:
                    continue
                edge_id = self._repository.upsert_edge(
                    workspace_id=workspace_id,
                    source_node_id=src_id,
                    target_node_id=tgt_id,
                    relationship_type=edge_cand.relationship_type,
                    relationship_description=edge_cand.relationship_description,
                    confidence_label=edge_cand.confidence_label,
                    extraction_method=edge_cand.extraction_method,
                )
                touched_edges.add(edge_id)
                if self._repository.attach_evidence(
                    workspace_id=workspace_id,
                    edge_id=edge_id,
                    evidence=edge_cand.evidence,
                ):
                    evidence_attached += 1

            processed_set = set(batch_result.processed_segment_ids)
            completed_items = [(ev, h) for ev, h in chunk if ev.segment_id in processed_set]
            skipped_budget = [(ev, h) for ev, h in chunk if ev.segment_id not in processed_set]
            self._repository.record_checkpoints(
                workspace_id=workspace_id,
                items=completed_items,
                status="completed",
            )
            if skipped_budget:
                self._repository.record_checkpoints(
                    workspace_id=workspace_id,
                    items=skipped_budget,
                    status="failed",
                    error_message="Skipped due to context character budget; reduce batch size and retry.",
                )
                failed_count += len(skipped_budget)

            processed_count += len(completed_items)

        return GraphBuildSummary(
            workspace_id=workspace_id,
            total_candidate_segments=len(candidates),
            processed_segments=processed_count,
            skipped_cached_segments=skipped_cached,
            failed_segments=failed_count,
            nodes_created_or_updated=len(touched_nodes),
            edges_created_or_updated=len(touched_edges),
            evidence_attached=evidence_attached,
            rejected_references=rejected_total,
            merge_decisions=merge_records,
            error_category=error_category,
            error_message=error_message,
        )
