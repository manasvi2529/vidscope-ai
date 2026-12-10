"""PostgreSQL full-text keyword search over transcript segments using GIN tsvector."""

from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import SearchError
from vidscope.db.models import TranscriptSegment, Video
from vidscope.retrieval.models import SearchResult


class KeywordSearchService:
    """Executes workspace-scoped PostgreSQL full-text search using the configured dictionary."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings or get_settings()

    def search(
        self,
        query: str,
        *,
        workspace_id: str,
        video_id: str | None = None,
        limit: int | None = None,
    ) -> list[SearchResult]:
        """Search transcript segments via websearch_to_tsquery and ts_rank_cd."""
        if not isinstance(query, str) or not query.strip():
            return []

        cleaned_query = query.strip()
        resolved_limit = max(1, limit or self._settings.search_default_limit)
        fts_config = self._settings.fts_language_config.strip() or "simple"

        try:
            ws_uuid = uuid.UUID(workspace_id)
            vid_uuid = uuid.UUID(video_id) if video_id is not None else None
        except ValueError as exc:
            raise SearchError(f"Invalid workspace or video UUID filter: {exc}") from exc

        tsquery_expr = func.websearch_to_tsquery(fts_config, cleaned_query)
        rank_expr = func.ts_rank_cd(TranscriptSegment.search_tsv, tsquery_expr).label(
            "kw_rank"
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
                        rank_expr,
                    )
                    .join(Video, Video.id == TranscriptSegment.video_id)
                    .where(
                        Video.workspace_id == ws_uuid,
                        TranscriptSegment.search_tsv.op("@@")(tsquery_expr),
                    )
                )
                if vid_uuid is not None:
                    stmt = stmt.where(TranscriptSegment.video_id == vid_uuid)

                stmt = stmt.order_by(
                    rank_expr.desc(), TranscriptSegment.id.asc()
                ).limit(resolved_limit)

                rows = session.execute(stmt).mappings().all()
                results: list[SearchResult] = []
                for idx, row in enumerate(rows, start=1):
                    kw_score = round(float(row["kw_rank"]), 6)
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
                            score=kw_score,
                            keyword_score=kw_score,
                            keyword_rank=idx,
                            match_source="keyword",
                        )
                    )
                return results
        except SQLAlchemyError as exc:
            raise SearchError(
                f"Keyword full-text search failed: {type(exc).__name__}"
            ) from exc
