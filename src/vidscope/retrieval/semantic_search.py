"""Semantic vector search over transcript segments using pgvector cosine distance."""

from __future__ import annotations

import uuid

from sqlalchemy import select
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
    ) -> list[SearchResult]:
        """Search embedded transcript segments by cosine similarity."""
        if not isinstance(query, str) or not query.strip():
            return []

        resolved_limit = max(1, limit or self._settings.search_default_limit)
        try:
            ws_uuid = uuid.UUID(workspace_id)
            vid_uuid = uuid.UUID(video_id) if video_id is not None else None
        except ValueError as exc:
            raise SearchError(f"Invalid workspace or video UUID filter: {exc}") from exc

        query_vector = self._embedding_service.embed_query(query.strip())
        distance_expr = TranscriptSegment.embedding.cosine_distance(query_vector).label(
            "distance"
        )

        try:
            with self._session_factory() as session:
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
                if vid_uuid is not None:
                    stmt = stmt.where(TranscriptSegment.video_id == vid_uuid)

                stmt = stmt.order_by(
                    distance_expr.asc(), TranscriptSegment.id.asc()
                ).limit(resolved_limit)

                rows = session.execute(stmt).mappings().all()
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
