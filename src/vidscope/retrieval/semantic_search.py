"""Semantic vector search over transcript segments using pgvector cosine distance."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from contextlib import nullcontext

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import SearchError
from vidscope.db.models import TranscriptSegment, Video
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.models import SearchResult


class SemanticSearchService:
    """Executes workspace-scoped cosine similarity search via pgvector HNSW."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        embedding_service: GeminiEmbeddingService,
        settings: Settings | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._embedding_service = embedding_service
        self._settings = settings or get_settings()

    def search(
        self,
        query: str,
        *,
        workspace_id: str,
        video_id: str | None = None,
        limit: int | None = None,
        session: Session | None = None,
    ) -> list[SearchResult]:
        """Search embedded transcript segments by cosine similarity."""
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
        """Search embedded segments across zero, one, or multiple videos in one SQL round-trip."""
        if not isinstance(query, str) or not query.strip():
            return []

        resolved_limit = max(1, limit or self._settings.search_default_limit)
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

        query_vector = self._embedding_service.embed_query(query.strip())
        distance_expr = TranscriptSegment.embedding.cosine_distance(query_vector).label(
            "distance"
        )

        try:
            ctx = nullcontext(session) if session is not None else self._session_factory()
            with ctx as active_session:
                if per_video_limit is not None and (vid_uuids is None or len(vid_uuids) > 1):
                    row_num = func.row_number().over(
                        partition_by=TranscriptSegment.video_id,
                        order_by=(distance_expr.asc(), TranscriptSegment.id.asc()),
                    ).label("vid_rank")
                    inner = (
                        select(
                            TranscriptSegment.id.label("id"),
                            TranscriptSegment.video_id.label("video_id"),
                            Video.workspace_id.label("workspace_id"),
                            Video.youtube_id.label("youtube_id"),
                            Video.title.label("title"),
                            Video.channel.label("channel"),
                            TranscriptSegment.cleaned_text.label("cleaned_text"),
                            TranscriptSegment.start_sec.label("start_sec"),
                            TranscriptSegment.end_sec.label("end_sec"),
                            distance_expr,
                            row_num,
                        )
                        .join(Video, Video.id == TranscriptSegment.video_id)
                        .where(
                            Video.workspace_id == ws_uuid,
                            TranscriptSegment.embedding.is_not(None),
                            TranscriptSegment.embedding_status == "completed",
                        )
                    )
                    if vid_uuids is not None:
                        inner = inner.where(TranscriptSegment.video_id.in_(vid_uuids))

                    ranked_sub = inner.subquery("per_video_ranked")
                    stmt = (
                        select(ranked_sub)
                        .where(ranked_sub.c.vid_rank <= max(1, per_video_limit))
                        .order_by(
                            ranked_sub.c.vid_rank.asc(),
                            ranked_sub.c.distance.asc(),
                            ranked_sub.c.id.asc(),
                        )
                        .limit(resolved_limit)
                    )
                else:
                    stmt = (
                        select(
                            TranscriptSegment.id,
                            TranscriptSegment.video_id,
                            Video.workspace_id,
                            Video.youtube_id,
                            Video.title,
                            Video.channel,
                            TranscriptSegment.cleaned_text,
                            TranscriptSegment.start_sec,
                            TranscriptSegment.end_sec,
                            distance_expr,
                        )
                        .join(Video, Video.id == TranscriptSegment.video_id)
                        .where(
                            Video.workspace_id == ws_uuid,
                            TranscriptSegment.embedding.is_not(None),
                            TranscriptSegment.embedding_status == "completed",
                        )
                    )
                    if vid_uuids is not None:
                        if len(vid_uuids) == 1:
                            stmt = stmt.where(TranscriptSegment.video_id == vid_uuids[0])
                        else:
                            stmt = stmt.where(TranscriptSegment.video_id.in_(vid_uuids))

                    stmt = stmt.order_by(
                        distance_expr.asc(), TranscriptSegment.id.asc()
                    ).limit(resolved_limit)

                rows = active_session.execute(stmt).mappings().all()
                results: list[SearchResult] = []
                for idx, row in enumerate(rows, start=1):
                    similarity = round(max(0.0, 1.0 - float(row["distance"])), 6)
                    results.append(
                        SearchResult(
                            segment_id=int(row["id"]),
                            video_id=str(row["video_id"]),
                            workspace_id=str(row["workspace_id"]),
                            youtube_id=row["youtube_id"],
                            video_title=row["title"],
                            channel=row["channel"],
                            cleaned_text=row["cleaned_text"],
                            start_sec=row["start_sec"],
                            end_sec=row["end_sec"],
                            score=similarity,
                            semantic_score=similarity,
                            semantic_rank=idx,
                            match_source="semantic",
                        )
                    )
                return results
        except SQLAlchemyError as exc:
            raise SearchError(
                f"Semantic vector search failed: {type(exc).__name__}"
            ) from exc
