"""PostgreSQL full-text keyword search over transcript segments using GIN tsvector."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from contextlib import nullcontext

from sqlalchemy import and_, func, literal_column, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, aliased, sessionmaker

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import SearchError
from vidscope.db.models import TranscriptSegment, Video
from vidscope.retrieval.models import SearchResult
from vidscope.retrieval.query_builder import (
    KeywordQueryPlan,
    build_keyword_query_plan,
    score_and_rank_candidates,
)


class KeywordSearchService:
    """Executes workspace-scoped PostgreSQL full-text search with query relaxation & quorum scoring."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings or get_settings()

    def _run_sql_query(
        self,
        session: Session,
        *,
        plan: KeywordQueryPlan,
        fts_config: str,
        ws_uuid: uuid.UUID,
        vid_uuids: list[uuid.UUID] | None,
        candidate_limit: int,
    ) -> tuple[list[dict[str, object]], dict[tuple[str, int], str]]:
        if plan.use_explicit_websearch:
            tsquery_expr = func.websearch_to_tsquery(fts_config, plan.raw_query)
        else:
            if not plan.or_tsquery:
                return [], {}
            tsquery_expr = func.to_tsquery(fts_config, plan.or_tsquery)

        rank_expr = func.ts_rank_cd(TranscriptSegment.search_tsv, tsquery_expr).label(
            "kw_rank"
        )
        prev_seg = aliased(TranscriptSegment)
        next_seg = aliased(TranscriptSegment)
        prev_text_expr = (
            select(prev_seg.cleaned_text)
            .where(
                prev_seg.video_id == TranscriptSegment.video_id,
                prev_seg.seq_idx == TranscriptSegment.seq_idx - 1,
            )
            .limit(1)
            .scalar_subquery()
            .label("prev_text")
        )
        next_text_expr = (
            select(next_seg.cleaned_text)
            .where(
                next_seg.video_id == TranscriptSegment.video_id,
                next_seg.seq_idx == TranscriptSegment.seq_idx + 1,
            )
            .limit(1)
            .scalar_subquery()
            .label("next_text")
        )
        stmt = (
            select(
                TranscriptSegment.id,
                TranscriptSegment.video_id,
                TranscriptSegment.seq_idx,
                Video.workspace_id,
                Video.youtube_id,
                Video.title,
                Video.channel,
                TranscriptSegment.cleaned_text,
                TranscriptSegment.start_sec,
                TranscriptSegment.end_sec,
                prev_text_expr,
                next_text_expr,
                rank_expr,
            )
            .join(Video, Video.id == TranscriptSegment.video_id)
            .where(
                Video.workspace_id == ws_uuid,
                TranscriptSegment.search_tsv.op("@@")(tsquery_expr),
            )
        )
        if vid_uuids is not None:
            if len(vid_uuids) == 1:
                stmt = stmt.where(TranscriptSegment.video_id == vid_uuids[0])
            else:
                stmt = stmt.where(TranscriptSegment.video_id.in_(vid_uuids))

        stmt = stmt.order_by(rank_expr.desc(), TranscriptSegment.id.asc()).limit(
            candidate_limit
        )
        rows = [dict(r) for r in session.execute(stmt).mappings().all()]
        neighbor_texts: dict[tuple[str, int], str] = {}
        if not rows or plan.use_explicit_websearch or not plan.concepts:
            return rows, neighbor_texts

        for row in rows:
            vid_str = str(row["video_id"])
            seq = int(row["seq_idx"])  # type: ignore[arg-type]
            if seq > 0 and row.get("prev_text"):
                neighbor_texts[(vid_str, seq - 1)] = str(row["prev_text"])
            if row.get("next_text"):
                neighbor_texts[(vid_str, seq + 1)] = str(row["next_text"])

        return rows, neighbor_texts

    def _build_ranked_results(
        self,
        *,
        plan: KeywordQueryPlan,
        rows: list[dict[str, object]],
        neighbor_texts: dict[tuple[str, int], str],
        resolved_limit: int,
        per_video_limit: int | None = None,
    ) -> list[SearchResult]:
        if not rows:
            return []

        if plan.use_explicit_websearch or not plan.concepts:
            ordered_pairs = [
                (r, round(float(r["kw_rank"]), 6))  # type: ignore[arg-type]
                for r in rows[:resolved_limit]
            ]
        else:
            row_by_id = {int(r["id"]): r for r in rows}  # type: ignore[arg-type]
            candidates = [
                (
                    int(r["id"]),  # type: ignore[arg-type]
                    str(r["video_id"]),
                    int(r["seq_idx"]),  # type: ignore[arg-type]
                    str(r["cleaned_text"]),
                    float(r["kw_rank"]),  # type: ignore[arg-type]
                )
                for r in rows
            ]
            scored = score_and_rank_candidates(
                plan,
                candidates,
                neighbor_texts=neighbor_texts,
                limit=max(len(candidates), resolved_limit),
            )
            if per_video_limit is not None and scored:
                buckets: dict[str, list[tuple[dict[str, object], float]]] = {}
                for item in scored:
                    vid_bucket = buckets.setdefault(item.video_id, [])
                    if len(vid_bucket) < per_video_limit:
                        vid_bucket.append((row_by_id[item.segment_id], item.combined_score))
                ordered_pairs = []
                max_len = max((len(b) for b in buckets.values()), default=0)
                for idx in range(max_len):
                    for b in buckets.values():
                        if idx < len(b):
                            ordered_pairs.append(b[idx])
                            if len(ordered_pairs) >= resolved_limit:
                                break
                    if len(ordered_pairs) >= resolved_limit:
                        break
            else:
                ordered_pairs = [
                    (row_by_id[item.segment_id], item.combined_score)
                    for item in scored[:resolved_limit]
                ]

        results: list[SearchResult] = []
        for idx, (row, kw_score) in enumerate(ordered_pairs, start=1):
            results.append(
                SearchResult(
                    segment_id=int(row["id"]),  # type: ignore[arg-type]
                    video_id=str(row["video_id"]),
                    workspace_id=str(row["workspace_id"]),
                    youtube_id=row["youtube_id"],  # type: ignore[arg-type]
                    video_title=str(row["title"]),
                    channel=row["channel"],  # type: ignore[arg-type]
                    cleaned_text=str(row["cleaned_text"]),
                    start_sec=row["start_sec"],  # type: ignore[arg-type]
                    end_sec=row["end_sec"],  # type: ignore[arg-type]
                    score=kw_score,
                    keyword_score=kw_score,
                    keyword_rank=idx,
                    match_source="keyword",
                )
            )
        return results

    def search(
        self,
        query: str,
        *,
        workspace_id: str,
        video_id: str | None = None,
        limit: int | None = None,
        session: Session | None = None,
    ) -> list[SearchResult]:
        """Search transcript segments via parameterized FTS and concept-quorum re-ranking."""
        return self.search_multi_video(
            query,
            workspace_id=workspace_id,
            video_ids=[video_id] if video_id is not None else None,
            limit=limit,
            session=session,
        )

    def search_multi_video(
        self,
        query: str,
        *,
        workspace_id: str,
        video_ids: Sequence[str] | None = None,
        per_video_limit: int | None = None,
        limit: int | None = None,
        session: Session | None = None,
    ) -> list[SearchResult]:
        """Execute a single batched FTS query across zero, one, or multiple selected videos."""
        if not isinstance(query, str) or not query.strip():
            return []

        resolved_limit = max(1, limit or self._settings.search_default_limit)
        fts_config = self._settings.fts_language_config.strip() or "simple"
        plan = build_keyword_query_plan(query)
        if not plan.raw_query or (not plan.use_explicit_websearch and not plan.or_tsquery):
            return []

        try:
            ws_uuid = uuid.UUID(workspace_id)
            vid_uuids: list[uuid.UUID] | None = None
            if video_ids is not None:
                cleaned_vids = [v for v in dict.fromkeys(video_ids) if v and v.strip()]
                if not cleaned_vids:
                    return []
                vid_uuids = [uuid.UUID(v) for v in cleaned_vids]
        except ValueError as exc:
            raise SearchError(f"Invalid workspace or video UUID filter: {exc}") from exc

        candidate_limit = min(
            300,
            max(resolved_limit * 6, (per_video_limit or resolved_limit) * 6 * max(1, len(vid_uuids or [1])), 80),
        )

        try:
            ctx = nullcontext(session) if session is not None else self._session_factory()
            with ctx as active_session:
                rows, neighbor_texts = self._run_sql_query(
                    active_session,
                    plan=plan,
                    fts_config=fts_config,
                    ws_uuid=ws_uuid,
                    vid_uuids=vid_uuids,
                    candidate_limit=candidate_limit,
                )
            return self._build_ranked_results(
                plan=plan,
                rows=rows,
                neighbor_texts=neighbor_texts,
                resolved_limit=resolved_limit,
                per_video_limit=per_video_limit,
            )
        except SQLAlchemyError as exc:
            raise SearchError(
                f"Keyword full-text search failed: {type(exc).__name__}"
            ) from exc
