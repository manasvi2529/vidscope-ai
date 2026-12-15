"""Streamlit Search Evidence view supporting Semantic, Keyword, and Hybrid RRF search."""

from __future__ import annotations

import streamlit as st
from sqlalchemy.orm import Session, sessionmaker

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import VidScopeError
from vidscope.db.repository import VideoRepository
from vidscope.ingestion.validator import build_timestamp_url, format_timestamp
from vidscope.retrieval.embedding_pipeline import TranscriptEmbeddingPipeline
from vidscope.retrieval.embeddings import GeminiEmbeddingService
from vidscope.retrieval.hybrid_search import HybridSearchService
from vidscope.retrieval.keyword_search import KeywordSearchService
from vidscope.retrieval.models import SearchMode, SearchResult
from vidscope.retrieval.semantic_search import SemanticSearchService

_MODE_LABELS = {
    "Hybrid (RRF)": SearchMode.HYBRID,
    "Semantic (pgvector)": SearchMode.SEMANTIC,
    "Keyword (PostgreSQL FTS)": SearchMode.KEYWORD,
}


def _render_result_card(rank: int, item: SearchResult) -> None:
    """Render a single ranked evidence match with timestamps and jump link."""
    start_lbl = format_timestamp(item.start_sec)
    end_lbl = format_timestamp(item.end_sec)
    time_range = f"{start_lbl} - {end_lbl}" if item.start_sec is not None else "No timestamp"

    with st.container(border=True):
        top_left, top_right = st.columns([4, 1])
        with top_left:
            channel_suffix = f" · {item.channel}" if item.channel else ""
            st.markdown(f"**#{rank} · {item.video_title}**{channel_suffix}")
        with top_right:
            st.markdown(f"**Score:** `{item.score:.4f}`")

        st.write(item.cleaned_text)

        meta_parts = [f"Time: `{time_range}`", f"Match: `{item.match_source}`"]
        if item.semantic_rank is not None and item.semantic_score is not None:
            meta_parts.append(
                f"Semantic: #{item.semantic_rank} (`{item.semantic_score:.4f}`)"
            )
        if item.keyword_rank is not None and item.keyword_score is not None:
            meta_parts.append(
                f"Keyword: #{item.keyword_rank} (`{item.keyword_score:.4f}`)"
            )
        if item.youtube_id and item.start_sec is not None:
            jump_url = build_timestamp_url(item.youtube_id, item.start_sec)
            meta_parts.append(f"[Watch at {start_lbl}]({jump_url})")

        st.caption(" · ".join(meta_parts))


def render_search_tab(
    repository: VideoRepository,
    session_factory: sessionmaker[Session],
    settings: Settings | None = None,
) -> None:
    """Render workspace-scoped Semantic, Keyword, and Hybrid RRF transcript search."""
    cfg = settings or get_settings()
    st.subheader("Search Transcript Evidence")
    st.caption(
        "Search across stored video transcripts using pgvector cosine similarity, "
        "PostgreSQL full-text search, or Hybrid Reciprocal Rank Fusion (RRF)."
    )

    try:
        workspaces = repository.list_workspaces()
    except VidScopeError as exc:
        st.error(exc.message)
        return

    if not workspaces:
        default_ws = repository.get_or_create_default_workspace()
        workspaces = [default_ws]

    ws_options = {f"{ws.name} ({ws.slug})": ws for ws in workspaces}
    ws_labels = list(ws_options.keys())
    active_ws_id = st.session_state.get("active_workspace_id")
    default_idx = next(
        (i for i, ws in enumerate(workspaces) if ws.id == active_ws_id), 0
    )
    col_ws, col_vid = st.columns(2)
    with col_ws:
        selected_ws_label = st.selectbox(
            "Workspace",
            ws_labels,
            index=default_idx,
            key="search_workspace_select",
        )
    selected_ws = ws_options[selected_ws_label]

    videos = repository.list_videos(workspace_id=selected_ws.id, limit=100)
    video_options: dict[str, str | None] = {"All videos in workspace": None}
    for v in videos:
        video_options[f"{v.title} ({v.segment_count} segments)"] = v.id

    with col_vid:
        selected_vid_label = st.selectbox(
            "Video Filter (optional)",
            list(video_options.keys()),
            key="search_video_select",
        )
    selected_video_id = video_options[selected_vid_label]

    stats = repository.get_embedding_stats(
        workspace_id=selected_ws.id, video_id=selected_video_id
    )
    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
    stat_col1.metric("Total Segments", stats.total_segments)
    stat_col2.metric("Embedded", stats.completed_segments)
    stat_col3.metric("Pending", stats.pending_segments)
    stat_col4.metric("Failed", stats.failed_segments)

    needs_embedding = stats.pending_segments + stats.failed_segments
    if needs_embedding > 0:
        if st.button(
            f"Generate Embeddings for {needs_embedding} Pending/Failed Segments",
            key="generate_missing_embeddings_btn",
        ):
            progress_bar = st.progress(0)
            status_text = st.empty()
            try:
                embed_svc = GeminiEmbeddingService(settings=cfg)
                embed_pipeline = TranscriptEmbeddingPipeline(
                    repository=repository,
                    embedding_service=embed_svc,
                    settings=cfg,
                )

                def _on_embed_progress(done: int, total: int, msg: str) -> None:
                    pct = int((done / total) * 100) if total > 0 else 100
                    progress_bar.progress(max(0, min(100, pct)))
                    status_text.caption(msg)

                summary = embed_pipeline.run(
                    workspace_id=selected_ws.id,
                    video_id=selected_video_id,
                    include_failed=True,
                    on_progress=_on_embed_progress,
                )
                if summary.failed_count > 0:
                    st.warning(
                        f"Embedded {summary.succeeded_count} segments; "
                        f"{summary.failed_count} failed (check logs/errors and retry)."
                    )
                else:
                    st.success(
                        f"Embedded {summary.succeeded_count} segments using "
                        f"`{summary.model}` ({summary.dimension}d)."
                    )
                st.rerun()
            except VidScopeError as exc:
                st.error(exc.message)
                if exc.hint:
                    st.info(exc.hint)

    with st.form("search_evidence_form", clear_on_submit=False):
        query_text = st.text_input(
            "Search Query",
            placeholder="e.g., How do weights and biases work in neural networks?",
            key="search_query_input",
        )
        col_mode, col_limit = st.columns([3, 1])
        with col_mode:
            mode_label = st.radio(
                "Search Mode",
                list(_MODE_LABELS.keys()),
                horizontal=True,
                key="search_mode_radio",
            )
        with col_limit:
            result_limit = st.number_input(
                "Max Results",
                min_value=1,
                max_value=50,
                value=cfg.search_default_limit,
                step=1,
                key="search_limit_input",
            )
        submitted = st.form_submit_button("Search", type="primary")

    if not submitted:
        return

    if not query_text.strip():
        st.warning("Enter a search query to retrieve matching transcript segments.")
        return

    mode = _MODE_LABELS[mode_label]
    if mode in {SearchMode.SEMANTIC, SearchMode.HYBRID} and stats.completed_segments == 0:
        st.warning(
            "No embedded segments exist in this selection yet. Generate embeddings above "
            "or switch to Keyword search."
        )
        if mode == SearchMode.SEMANTIC:
            return

    try:
        keyword_svc = KeywordSearchService(session_factory=session_factory, settings=cfg)
        if mode == SearchMode.KEYWORD:
            results = keyword_svc.search(
                query_text,
                workspace_id=selected_ws.id,
                video_id=selected_video_id,
                limit=int(result_limit),
            )
        else:
            embed_svc = GeminiEmbeddingService(settings=cfg)
            semantic_svc = SemanticSearchService(
                session_factory=session_factory,
                embedding_service=embed_svc,
                settings=cfg,
            )
            hybrid_svc = HybridSearchService(
                semantic_service=semantic_svc,
                keyword_service=keyword_svc,
                settings=cfg,
            )
            results = hybrid_svc.search(
                query_text,
                workspace_id=selected_ws.id,
                mode=mode,
                video_id=selected_video_id,
                limit=int(result_limit),
            )
    except VidScopeError as exc:
        st.error(exc.message)
        if exc.hint:
            st.info(exc.hint)
        return

    if not results:
        st.info("No matching transcript segments were found for this query.")
        return

    st.success(f"Found {len(results)} matching segments ({mode.value} search).")
    for idx, item in enumerate(results, start=1):
        _render_result_card(idx, item)
