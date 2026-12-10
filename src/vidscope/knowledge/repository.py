"""PostgreSQL repository for workspace-scoped knowledge nodes, edges, evidence, checkpoints, and reports."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone

from sqlalchemy import delete, func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from vidscope.answering.models import EvidenceItem
from vidscope.core.exceptions import CitationValidationError, StorageError, sanitize_error_message
from vidscope.db.models import (
    KnowledgeEdge,
    KnowledgeEvidence,
    KnowledgeExtractionCheckpoint,
    KnowledgeNode,
    ResearchReportRecord,
    TranscriptSegment,
    Video,
)
from vidscope.db.session import session_scope
from vidscope.ingestion.validator import build_timestamp_url, format_timestamp
from vidscope.knowledge.entity_resolution import ExistingNodeCandidate, normalize_surface_name
from vidscope.knowledge.models import (
    ConfidenceLabel,
    KnowledgeEdgeDTO,
    KnowledgeEvidenceRecord,
    KnowledgeNodeDTO,
    NodeType,
    ProvenanceType,
)

EXTRACTION_PIPELINE_VERSION = "kg-v1"


def compute_segment_content_hash(cleaned_text: str) -> str:
    """Compute stable hash over cleaned transcript text + extractor version for resumable checkpoints."""
    payload = f"{EXTRACTION_PIPELINE_VERSION}|{(cleaned_text or '').strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_uuid(raw_id: str, label: str = "identifier") -> uuid.UUID:
    try:
        return uuid.UUID(str(raw_id))
    except (ValueError, TypeError) as exc:
        raise StorageError(f"Invalid UUID for {label}: {raw_id!r}") from exc


def _load_surface_forms(raw_json: str) -> list[str]:
    try:
        parsed = json.loads(raw_json or "[]")
        if isinstance(parsed, list):
            return [str(x) for x in parsed if str(x).strip()]
    except json.JSONDecodeError:
        pass
    return []


def _to_node_type(raw: str) -> NodeType:
    try:
        return NodeType(raw)
    except ValueError:
        return NodeType.CONCEPT


def _to_provenance(raw: str) -> ProvenanceType:
    try:
        return ProvenanceType(raw)
    except ValueError:
        return ProvenanceType.PARAPHRASED


def _to_confidence(raw: str) -> ConfidenceLabel:
    try:
        return ConfidenceLabel(raw)
    except ValueError:
        return ConfidenceLabel.MEDIUM


class KnowledgeGraphRepository:
    """Transactional, workspace-isolated repository for Knowledge Graph and Report persistence."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def fetch_segments_for_extraction(
        self,
        *,
        workspace_id: str,
        video_ids: Sequence[str] | None = None,
        limit: int = 48,
        force_reprocess: bool = False,
    ) -> tuple[list[tuple[EvidenceItem, str]], int]:
        """Fetch uncached transcript segments belonging strictly to `workspace_id`."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            video_uuids = [_parse_uuid(v, "video_id") for v in video_ids] if video_ids else None

            with self._session_factory() as session:
                if video_uuids:
                    found_videos = {
                        row[0]
                        for row in session.execute(
                            select(Video.id).where(
                                Video.workspace_id == ws_uuid,
                                Video.id.in_(video_uuids),
                            )
                        ).all()
                    }
                    if len(found_videos) != len(set(video_uuids)):
                        raise CitationValidationError(
                            "One or more selected videos do not belong to the active workspace."
                        )

                stmt = (
                    select(
                        TranscriptSegment.id,
                        TranscriptSegment.video_id,
                        TranscriptSegment.cleaned_text,
                        TranscriptSegment.start_sec,
                        TranscriptSegment.end_sec,
                        Video.workspace_id,
                        Video.youtube_id,
                        Video.title,
                        Video.channel,
                        KnowledgeExtractionCheckpoint.content_hash.label("cp_hash"),
                        KnowledgeExtractionCheckpoint.status.label("cp_status"),
                    )
                    .join(Video, Video.id == TranscriptSegment.video_id)
                    .outerjoin(
                        KnowledgeExtractionCheckpoint,
                        KnowledgeExtractionCheckpoint.segment_id == TranscriptSegment.id,
                    )
                    .where(Video.workspace_id == ws_uuid)
                    .order_by(TranscriptSegment.video_id.asc(), TranscriptSegment.seq_idx.asc())
                )
                if video_uuids:
                    stmt = stmt.where(TranscriptSegment.video_id.in_(video_uuids))

                rows = session.execute(stmt).all()
                candidates: list[tuple[EvidenceItem, str]] = []
                skipped_cached = 0

                for row in rows:
                    text_val = (row.cleaned_text or "").strip()
                    if not text_val:
                        continue
                    content_hash = compute_segment_content_hash(text_val)
                    if (
                        not force_reprocess
                        and row.cp_status == "completed"
                        and row.cp_hash == content_hash
                    ):
                        skipped_cached += 1
                        continue

                    idx = len(candidates) + 1
                    ts_url = (
                        build_timestamp_url(row.youtube_id, row.start_sec)
                        if row.youtube_id
                        else None
                    )
                    ev = EvidenceItem(
                        evidence_id=f"E{idx}",
                        segment_id=int(row.id),
                        video_id=str(row.video_id),
                        workspace_id=str(row.workspace_id),
                        youtube_id=row.youtube_id,
                        video_title=row.title,
                        channel=row.channel,
                        cleaned_text=text_val,
                        start_sec=row.start_sec,
                        end_sec=row.end_sec,
                        score=1.0,
                        semantic_score=None,
                        keyword_score=None,
                        semantic_rank=None,
                        keyword_rank=None,
                        rrf_score=None,
                        match_source="transcript_segment",
                        inclusion_reason="Sequential workspace transcript extraction",
                        timestamp_label=format_timestamp(row.start_sec),
                        timestamp_url=ts_url,
                    )
                    candidates.append((ev, content_hash))
                    if len(candidates) >= limit:
                        break

                return candidates, skipped_cached
        except CitationValidationError:
            raise
        except (ValueError, SQLAlchemyError) as exc:
            raise StorageError(
                f"Failed to load transcript segments for knowledge extraction: {type(exc).__name__}"
            ) from exc

    def list_existing_node_candidates(
        self, workspace_id: str
    ) -> dict[tuple[str, NodeType], ExistingNodeCandidate]:
        """Load existing canonical node descriptors for entity resolution in `workspace_id`."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            with self._session_factory() as session:
                rows = session.execute(
                    select(
                        KnowledgeNode.canonical_key,
                        KnowledgeNode.canonical_name,
                        KnowledgeNode.node_type,
                        KnowledgeNode.description,
                    ).where(KnowledgeNode.workspace_id == ws_uuid)
                ).all()
                out: dict[tuple[str, NodeType], ExistingNodeCandidate] = {}
                for row in rows:
                    nt = _to_node_type(row.node_type)
                    out[(row.canonical_key, nt)] = ExistingNodeCandidate(
                        canonical_key=row.canonical_key,
                        canonical_name=row.canonical_name,
                        node_type=nt,
                        description=row.description,
                    )
                return out
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to list workspace knowledge nodes: {type(exc).__name__}"
            ) from exc

    def upsert_node(
        self,
        *,
        workspace_id: str,
        canonical_key: str,
        canonical_name: str,
        node_type: NodeType,
        surface_form: str,
        description: str | None = None,
    ) -> str:
        """Create or update a workspace knowledge node idempotently, merging surface forms."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            with session_scope(self._session_factory) as session:
                existing = session.execute(
                    select(KnowledgeNode).where(
                        KnowledgeNode.workspace_id == ws_uuid,
                        KnowledgeNode.canonical_key == canonical_key,
                        KnowledgeNode.node_type == node_type.value,
                    )
                ).scalar_one_or_none()

                if existing is not None:
                    forms = _load_surface_forms(existing.surface_forms_json)
                    if surface_form and surface_form not in forms:
                        forms.append(surface_form)
                        existing.surface_forms_json = json.dumps(forms, ensure_ascii=False)
                    if (not existing.description) and description:
                        existing.description = description
                    session.flush()
                    return str(existing.id)

                initial_forms = [canonical_name]
                if surface_form and surface_form not in initial_forms:
                    initial_forms.append(surface_form)

                node = KnowledgeNode(
                    workspace_id=ws_uuid,
                    canonical_key=canonical_key,
                    canonical_name=canonical_name,
                    node_type=node_type.value,
                    description=description,
                    surface_forms_json=json.dumps(initial_forms, ensure_ascii=False),
                )
                session.add(node)
                session.flush()
                return str(node.id)
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to upsert knowledge node '{canonical_name}': {type(exc).__name__}"
            ) from exc

    def upsert_edge(
        self,
        *,
        workspace_id: str,
        source_node_id: str,
        target_node_id: str,
        relationship_type: str,
        relationship_description: str,
        confidence_label: ConfidenceLabel,
        extraction_method: ProvenanceType,
    ) -> str:
        """Create or update a same-workspace directed relationship idempotently."""
        if source_node_id == target_node_id:
            raise StorageError("Cannot create self-referential knowledge graph edge.")
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            src_uuid = _parse_uuid(source_node_id, "source_node_id")
            tgt_uuid = _parse_uuid(target_node_id, "target_node_id")
            eff_confidence = (
                ConfidenceLabel.INFERRED_ONLY
                if extraction_method == ProvenanceType.MODEL_INFERRED
                else confidence_label
            )

            with session_scope(self._session_factory) as session:
                existing = session.execute(
                    select(KnowledgeEdge).where(
                        KnowledgeEdge.workspace_id == ws_uuid,
                        KnowledgeEdge.source_node_id == src_uuid,
                        KnowledgeEdge.target_node_id == tgt_uuid,
                        KnowledgeEdge.relationship_type == relationship_type,
                        KnowledgeEdge.extraction_method == extraction_method.value,
                    )
                ).scalar_one_or_none()

                if existing is not None:
                    if not existing.relationship_description and relationship_description:
                        existing.relationship_description = relationship_description
                    session.flush()
                    return str(existing.id)

                edge = KnowledgeEdge(
                    workspace_id=ws_uuid,
                    source_node_id=src_uuid,
                    target_node_id=tgt_uuid,
                    relationship_type=relationship_type,
                    relationship_description=relationship_description,
                    confidence_label=eff_confidence.value,
                    extraction_method=extraction_method.value,
                )
                session.add(edge)
                session.flush()
                return str(edge.id)
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to upsert knowledge edge '{relationship_type}': {type(exc).__name__}"
            ) from exc

    def attach_evidence(
        self,
        *,
        workspace_id: str,
        evidence: KnowledgeEvidenceRecord,
        node_id: str | None = None,
        edge_id: str | None = None,
    ) -> bool:
        """Attach deduplicated segment provenance to a node OR edge within the same workspace."""
        if (node_id is None) == (edge_id is None):
            raise StorageError("KnowledgeEvidence requires exactly one of node_id or edge_id.")
        if evidence.workspace_id != workspace_id:
            raise CitationValidationError("Cannot attach cross-workspace evidence.")

        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            vid_uuid = _parse_uuid(evidence.video_id, "video_id")
            n_uuid = _parse_uuid(node_id, "node_id") if node_id else None
            e_uuid = _parse_uuid(edge_id, "edge_id") if edge_id else None

            with session_scope(self._session_factory) as session:
                if n_uuid is not None:
                    stmt = (
                        pg_insert(KnowledgeEvidence)
                        .values(
                            workspace_id=ws_uuid,
                            node_id=n_uuid,
                            edge_id=None,
                            video_id=vid_uuid,
                            segment_id=evidence.segment_id,
                            evidence_text=None,  # Authoritative excerpt resolves via segment_id join.
                            evidence_type=evidence.evidence_type.value,
                            start_sec=evidence.start_sec,
                            end_sec=evidence.end_sec,
                        )
                        .on_conflict_do_nothing(
                            index_elements=[
                                KnowledgeEvidence.node_id,
                                KnowledgeEvidence.segment_id,
                                KnowledgeEvidence.evidence_type,
                            ],
                            index_where=KnowledgeEvidence.node_id.is_not(None),
                        )
                        .returning(KnowledgeEvidence.id)
                    )
                else:
                    stmt = (
                        pg_insert(KnowledgeEvidence)
                        .values(
                            workspace_id=ws_uuid,
                            node_id=None,
                            edge_id=e_uuid,
                            video_id=vid_uuid,
                            segment_id=evidence.segment_id,
                            evidence_text=None,
                            evidence_type=evidence.evidence_type.value,
                            start_sec=evidence.start_sec,
                            end_sec=evidence.end_sec,
                        )
                        .on_conflict_do_nothing(
                            index_elements=[
                                KnowledgeEvidence.edge_id,
                                KnowledgeEvidence.segment_id,
                                KnowledgeEvidence.evidence_type,
                            ],
                            index_where=KnowledgeEvidence.edge_id.is_not(None),
                        )
                        .returning(KnowledgeEvidence.id)
                    )

                inserted_id = session.execute(stmt).scalar_one_or_none()
                return inserted_id is not None
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to attach knowledge evidence (seg={evidence.segment_id}): {type(exc).__name__}"
            ) from exc

    def record_checkpoints(
        self,
        *,
        workspace_id: str,
        items: Sequence[tuple[EvidenceItem, str]],
        status: str,
        error_message: str | None = None,
    ) -> None:
        """Persist per-segment extraction checkpoints so runs are resumable and idempotent."""
        if not items:
            return
        safe_err = sanitize_error_message(error_message)[:500] if error_message else None
        now = datetime.now(timezone.utc)
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            with session_scope(self._session_factory) as session:
                for ev, content_hash in items:
                    vid_uuid = _parse_uuid(ev.video_id, "video_id")
                    stmt = (
                        pg_insert(KnowledgeExtractionCheckpoint)
                        .values(
                            workspace_id=ws_uuid,
                            video_id=vid_uuid,
                            segment_id=ev.segment_id,
                            content_hash=content_hash,
                            status=status,
                            error_message=safe_err,
                            processed_at=now,
                        )
                        .on_conflict_do_update(
                            index_elements=[KnowledgeExtractionCheckpoint.segment_id],
                            set_={
                                "content_hash": content_hash,
                                "status": status,
                                "error_message": safe_err,
                                "processed_at": now,
                            },
                        )
                    )
                    session.execute(stmt)
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to save knowledge extraction checkpoints: {type(exc).__name__}"
            ) from exc

    def get_checkpoint_stats(self, workspace_id: str, *, video_id: str | None = None) -> dict[str, int]:
        """Return total/completed/failed segment counts for Knowledge Graph extraction."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            vid_uuid = _parse_uuid(video_id, "video_id") if video_id else None
            with self._session_factory() as session:
                total_stmt = (
                    select(func.count(TranscriptSegment.id))
                    .select_from(TranscriptSegment)
                    .join(Video, Video.id == TranscriptSegment.video_id)
                    .where(Video.workspace_id == ws_uuid)
                )
                if vid_uuid is not None:
                    total_stmt = total_stmt.where(Video.id == vid_uuid)
                total = int(session.execute(total_stmt).scalar_one() or 0)

                cp_stmt = (
                    select(KnowledgeExtractionCheckpoint.status, func.count())
                    .where(KnowledgeExtractionCheckpoint.workspace_id == ws_uuid)
                    .group_by(KnowledgeExtractionCheckpoint.status)
                )
                if vid_uuid is not None:
                    cp_stmt = cp_stmt.where(KnowledgeExtractionCheckpoint.video_id == vid_uuid)
                counts = {row[0]: int(row[1]) for row in session.execute(cp_stmt).all()}
                return {
                    "total_segments": total,
                    "completed_segments": counts.get("completed", 0),
                    "failed_segments": counts.get("failed", 0),
                    "pending_segments": max(0, total - counts.get("completed", 0)),
                }
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to query checkpoint stats: {type(exc).__name__}"
            ) from exc

    def _hydrate_evidence_map(
        self,
        session: Session,
        *,
        workspace_id: uuid.UUID,
        node_ids: Sequence[uuid.UUID] | None = None,
        edge_ids: Sequence[uuid.UUID] | None = None,
    ) -> dict[str, list[KnowledgeEvidenceRecord]]:
        stmt = (
            select(
                KnowledgeEvidence.node_id,
                KnowledgeEvidence.edge_id,
                KnowledgeEvidence.workspace_id,
                KnowledgeEvidence.video_id,
                KnowledgeEvidence.segment_id,
                KnowledgeEvidence.evidence_type,
                KnowledgeEvidence.start_sec,
                KnowledgeEvidence.end_sec,
                KnowledgeEvidence.evidence_text,
                Video.title.label("video_title"),
                Video.youtube_id.label("youtube_id"),
                TranscriptSegment.cleaned_text.label("segment_text"),
            )
            .join(Video, Video.id == KnowledgeEvidence.video_id)
            .join(TranscriptSegment, TranscriptSegment.id == KnowledgeEvidence.segment_id)
            .where(KnowledgeEvidence.workspace_id == workspace_id)
            .order_by(Video.title.asc(), KnowledgeEvidence.start_sec.asc().nulls_last())
        )
        if node_ids is not None:
            if not node_ids:
                return {}
            stmt = stmt.where(KnowledgeEvidence.node_id.in_(node_ids))
        if edge_ids is not None:
            if not edge_ids:
                return {}
            stmt = stmt.where(KnowledgeEvidence.edge_id.in_(edge_ids))

        rows = session.execute(stmt).all()
        grouped: dict[str, list[KnowledgeEvidenceRecord]] = {}
        for row in rows:
            target_key = str(row.node_id) if row.node_id is not None else str(row.edge_id)
            start_s = row.start_sec
            ts_url = build_timestamp_url(row.youtube_id, start_s) if row.youtube_id else None
            rec = KnowledgeEvidenceRecord(
                workspace_id=str(row.workspace_id),
                video_id=str(row.video_id),
                video_title=row.video_title,
                segment_id=int(row.segment_id),
                start_sec=row.start_sec,
                end_sec=row.end_sec,
                excerpt=row.segment_text or row.evidence_text or "",
                evidence_type=_to_provenance(row.evidence_type),
                youtube_id=row.youtube_id,
                timestamp_url=ts_url,
                timestamp_label=format_timestamp(start_s),
            )
            grouped.setdefault(target_key, []).append(rec)
        return grouped

    def _hydrate_nodes(
        self,
        session: Session,
        *,
        workspace_id: uuid.UUID,
        rows: Sequence[KnowledgeNode],
        include_evidence: bool = True,
    ) -> list[KnowledgeNodeDTO]:
        if not rows:
            return []
        node_ids = [r.id for r in rows]
        ev_map = (
            self._hydrate_evidence_map(session, workspace_id=workspace_id, node_ids=node_ids)
            if include_evidence
            else {}
        )
        dtos: list[KnowledgeNodeDTO] = []
        for row in rows:
            nid = str(row.id)
            evs = ev_map.get(nid, [])
            video_ids = list(dict.fromkeys(e.video_id for e in evs))
            video_titles = list(dict.fromkeys(e.video_title for e in evs))
            dtos.append(
                KnowledgeNodeDTO(
                    id=nid,
                    workspace_id=str(row.workspace_id),
                    canonical_key=row.canonical_key,
                    canonical_name=row.canonical_name,
                    node_type=_to_node_type(row.node_type),
                    description=row.description,
                    surface_forms=_load_surface_forms(row.surface_forms_json),
                    supporting_video_ids=video_ids,
                    supporting_video_titles=video_titles,
                    evidence_count=len(evs),
                    evidence=evs,
                )
            )
        return dtos

    def _hydrate_edges(
        self,
        session: Session,
        *,
        workspace_id: uuid.UUID,
        edge_rows: Sequence[KnowledgeEdge],
    ) -> list[KnowledgeEdgeDTO]:
        if not edge_rows:
            return []
        node_ids = list(
            {r.source_node_id for r in edge_rows} | {r.target_node_id for r in edge_rows}
        )
        node_rows = session.execute(
            select(KnowledgeNode).where(
                KnowledgeNode.workspace_id == workspace_id,
                KnowledgeNode.id.in_(node_ids),
            )
        ).scalars().all()
        node_by_id = {r.id: r for r in node_rows}

        ev_map = self._hydrate_evidence_map(
            session, workspace_id=workspace_id, edge_ids=[r.id for r in edge_rows]
        )

        dtos: list[KnowledgeEdgeDTO] = []
        for row in edge_rows:
            src = node_by_id.get(row.source_node_id)
            tgt = node_by_id.get(row.target_node_id)
            if src is None or tgt is None:
                continue
            eid = str(row.id)
            evs = ev_map.get(eid, [])
            method = _to_provenance(row.extraction_method)
            if not evs and method != ProvenanceType.MODEL_INFERRED:
                continue
            dtos.append(
                KnowledgeEdgeDTO(
                    id=eid,
                    workspace_id=str(row.workspace_id),
                    source_node_id=str(row.source_node_id),
                    source_name=src.canonical_name,
                    source_type=_to_node_type(src.node_type),
                    target_node_id=str(row.target_node_id),
                    target_name=tgt.canonical_name,
                    target_type=_to_node_type(tgt.node_type),
                    relationship_type=row.relationship_type,
                    relationship_description=row.relationship_description,
                    confidence_label=_to_confidence(row.confidence_label),
                    extraction_method=method,
                    evidence_count=len(evs),
                    evidence=evs,
                )
            )
        return dtos

    def search_nodes(
        self,
        *,
        workspace_id: str,
        query: str = "",
        node_type: NodeType | None = None,
        video_id: str | None = None,
        limit: int = 100,
    ) -> list[KnowledgeNodeDTO]:
        """Search workspace knowledge nodes filtered by optional query, type, or video."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            with self._session_factory() as session:
                stmt = select(KnowledgeNode).where(KnowledgeNode.workspace_id == ws_uuid)
                cleaned = (query or "").strip()
                if cleaned:
                    pattern = f"%{cleaned}%"
                    norm_pattern = f"%{normalize_surface_name(cleaned)}%"
                    stmt = stmt.where(
                        or_(
                            KnowledgeNode.canonical_name.ilike(pattern),
                            KnowledgeNode.canonical_key.ilike(norm_pattern),
                            KnowledgeNode.surface_forms_json.ilike(pattern),
                            KnowledgeNode.description.ilike(pattern),
                        )
                    )
                if node_type is not None:
                    stmt = stmt.where(KnowledgeNode.node_type == node_type.value)
                if video_id is not None:
                    vid_uuid = _parse_uuid(video_id, "video_id")
                    node_subq = (
                        select(KnowledgeEvidence.node_id)
                        .where(
                            KnowledgeEvidence.workspace_id == ws_uuid,
                            KnowledgeEvidence.video_id == vid_uuid,
                            KnowledgeEvidence.node_id.is_not(None),
                        )
                        .distinct()
                    )
                    stmt = stmt.where(KnowledgeNode.id.in_(node_subq))

                stmt = stmt.order_by(KnowledgeNode.canonical_name.asc()).limit(limit)
                rows = session.execute(stmt).scalars().all()
                return self._hydrate_nodes(session, workspace_id=ws_uuid, rows=rows)
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to query knowledge nodes: {type(exc).__name__}"
            ) from exc

    def get_node(self, *, workspace_id: str, node_id_or_name: str) -> KnowledgeNodeDTO | None:
        """Resolve a workspace node by UUID or canonical/surface name."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            with self._session_factory() as session:
                node_row: KnowledgeNode | None = None
                try:
                    n_uuid = uuid.UUID(node_id_or_name)
                    node_row = session.execute(
                        select(KnowledgeNode).where(
                            KnowledgeNode.workspace_id == ws_uuid,
                            KnowledgeNode.id == n_uuid,
                        )
                    ).scalar_one_or_none()
                except (ValueError, TypeError):
                    norm_key = normalize_surface_name(node_id_or_name)
                    node_row = session.execute(
                        select(KnowledgeNode)
                        .where(
                            KnowledgeNode.workspace_id == ws_uuid,
                            or_(
                                KnowledgeNode.canonical_key == norm_key,
                                KnowledgeNode.canonical_name.ilike(node_id_or_name.strip()),
                            ),
                        )
                        .limit(1)
                    ).scalar_one_or_none()

                if node_row is None:
                    return None
                return self._hydrate_nodes(session, workspace_id=ws_uuid, rows=[node_row])[0]
        except SQLAlchemyError as exc:
            raise StorageError(f"Failed to fetch node: {type(exc).__name__}") from exc

    def get_incident_edges(
        self, *, workspace_id: str, node_ids: Sequence[str]
    ) -> list[KnowledgeEdgeDTO]:
        """Fetch all same-workspace edges connected to any of `node_ids`."""
        if not node_ids:
            return []
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            uuids = [_parse_uuid(nid, "node_id") for nid in node_ids]
            with self._session_factory() as session:
                rows = session.execute(
                    select(KnowledgeEdge).where(
                        KnowledgeEdge.workspace_id == ws_uuid,
                        or_(
                            KnowledgeEdge.source_node_id.in_(uuids),
                            KnowledgeEdge.target_node_id.in_(uuids),
                        ),
                    )
                ).scalars().all()
                return self._hydrate_edges(session, workspace_id=ws_uuid, edge_rows=rows)
        except SQLAlchemyError as exc:
            raise StorageError(
                f"Failed to query incident knowledge edges: {type(exc).__name__}"
            ) from exc

    def get_edge(self, *, workspace_id: str, edge_id: str) -> KnowledgeEdgeDTO | None:
        """Fetch a single workspace edge with hydrated source evidence."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            e_uuid = _parse_uuid(edge_id, "edge_id")
            with self._session_factory() as session:
                row = session.execute(
                    select(KnowledgeEdge).where(
                        KnowledgeEdge.workspace_id == ws_uuid,
                        KnowledgeEdge.id == e_uuid,
                    )
                ).scalar_one_or_none()
                if row is None:
                    return None
                edges = self._hydrate_edges(session, workspace_id=ws_uuid, edge_rows=[row])
                return edges[0] if edges else None
        except SQLAlchemyError as exc:
            raise StorageError(f"Failed to fetch edge: {type(exc).__name__}") from exc

    def get_nodes_by_ids(
        self, *, workspace_id: str, node_ids: Sequence[str]
    ) -> list[KnowledgeNodeDTO]:
        """Fetch multiple hydrated workspace nodes by UUID."""
        if not node_ids:
            return []
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            uuids = [_parse_uuid(nid, "node_id") for nid in node_ids]
            with self._session_factory() as session:
                rows = session.execute(
                    select(KnowledgeNode)
                    .where(
                        KnowledgeNode.workspace_id == ws_uuid,
                        KnowledgeNode.id.in_(uuids),
                    )
                    .order_by(KnowledgeNode.canonical_name.asc())
                ).scalars().all()
                return self._hydrate_nodes(session, workspace_id=ws_uuid, rows=rows)
        except SQLAlchemyError as exc:
            raise StorageError(f"Failed to fetch nodes by IDs: {type(exc).__name__}") from exc

    def get_shared_nodes(
        self,
        *,
        workspace_id: str,
        video_ids: Sequence[str] | None = None,
        min_videos: int = 2,
    ) -> list[KnowledgeNodeDTO]:
        """Return workspace concepts/nodes supported by at least `min_videos` distinct videos."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            with self._session_factory() as session:
                subq = select(KnowledgeEvidence.node_id).where(
                    KnowledgeEvidence.workspace_id == ws_uuid,
                    KnowledgeEvidence.node_id.is_not(None),
                )
                if video_ids:
                    vid_uuids = [_parse_uuid(v, "video_id") for v in video_ids]
                    subq = subq.where(KnowledgeEvidence.video_id.in_(vid_uuids))
                subq = (
                    subq.group_by(KnowledgeEvidence.node_id)
                    .having(func.count(func.distinct(KnowledgeEvidence.video_id)) >= min_videos)
                )
                rows = session.execute(
                    select(KnowledgeNode)
                    .where(
                        KnowledgeNode.workspace_id == ws_uuid,
                        KnowledgeNode.id.in_(subq),
                    )
                    .order_by(KnowledgeNode.canonical_name.asc())
                ).scalars().all()
                return self._hydrate_nodes(session, workspace_id=ws_uuid, rows=rows)
        except SQLAlchemyError as exc:
            raise StorageError(f"Failed to query shared concepts: {type(exc).__name__}") from exc

    def get_unique_nodes_for_video(
        self, *, workspace_id: str, video_id: str
    ) -> list[KnowledgeNodeDTO]:
        """Return workspace concepts/nodes evidenced solely inside `video_id`."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            vid_uuid = _parse_uuid(video_id, "video_id")
            with self._session_factory() as session:
                in_target = (
                    select(KnowledgeEvidence.node_id)
                    .where(
                        KnowledgeEvidence.workspace_id == ws_uuid,
                        KnowledgeEvidence.video_id == vid_uuid,
                        KnowledgeEvidence.node_id.is_not(None),
                    )
                    .distinct()
                )
                in_others = (
                    select(KnowledgeEvidence.node_id)
                    .where(
                        KnowledgeEvidence.workspace_id == ws_uuid,
                        KnowledgeEvidence.video_id != vid_uuid,
                        KnowledgeEvidence.node_id.is_not(None),
                    )
                    .distinct()
                )
                rows = session.execute(
                    select(KnowledgeNode)
                    .where(
                        KnowledgeNode.workspace_id == ws_uuid,
                        KnowledgeNode.id.in_(in_target),
                        ~KnowledgeNode.id.in_(in_others),
                    )
                    .order_by(KnowledgeNode.canonical_name.asc())
                ).scalars().all()
                return self._hydrate_nodes(session, workspace_id=ws_uuid, rows=rows)
        except SQLAlchemyError as exc:
            raise StorageError(f"Failed to query unique concepts: {type(exc).__name__}") from exc

    def save_report(
        self,
        *,
        workspace_id: str,
        report_type: str,
        title: str,
        research_question: str,
        selected_video_ids: Sequence[str],
        report_payload_json: str,
    ) -> str:
        """Persist a citation-validated research report for offline inspection and export."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            with session_scope(self._session_factory) as session:
                rec = ResearchReportRecord(
                    workspace_id=ws_uuid,
                    report_type=report_type,
                    title=title,
                    research_question=research_question,
                    selected_video_ids_json=json.dumps(list(selected_video_ids)),
                    report_payload_json=report_payload_json,
                )
                session.add(rec)
                session.flush()
                return str(rec.id)
        except SQLAlchemyError as exc:
            raise StorageError(f"Failed to save research report: {type(exc).__name__}") from exc

    def list_reports(
        self, *, workspace_id: str, limit: int = 25
    ) -> list[dict[str, str]]:
        """List saved research reports in `workspace_id` newest first."""
        try:
            ws_uuid = _parse_uuid(workspace_id, "workspace_id")
            with self._session_factory() as session:
                rows = session.execute(
                    select(ResearchReportRecord)
                    .where(ResearchReportRecord.workspace_id == ws_uuid)
                    .order_by(ResearchReportRecord.created_at.desc())
                    .limit(limit)
                ).scalars().all()
                return [
                    {
                        "id": str(r.id),
                        "workspace_id": str(r.workspace_id),
                        "report_type": r.report_type,
                        "title": r.title,
                        "research_question": r.research_question,
                        "report_payload_json": r.report_payload_json,
                        "created_at_iso": r.created_at.isoformat(),
                    }
                    for r in rows
                ]
        except SQLAlchemyError as exc:
            raise StorageError(f"Failed to list research reports: {type(exc).__name__}") from exc
