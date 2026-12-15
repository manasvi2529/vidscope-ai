"""Upgraded Video Library, media cards, transcript preview, search/indexing, and ingestion tabs."""

from __future__ import annotations

import streamlit as st
from sqlalchemy.orm import Session, sessionmaker

from vidscope.core.config import Settings, get_settings
from vidscope.core.exceptions import VidScopeError
from vidscope.db.repository import VideoRepository, VideoSummary
from vidscope.ingestion.pipeline import IngestionPipeline
from vidscope.ingestion.validator import format_timestamp
from vidscope.ui.components import render_segment_browser
from vidscope.ui.ingestion_view import (
    render_fallback_upload_tab,
    render_youtube_ingestion_tab,
)
from vidscope.ui.search_view import render_search_tab
from vidscope.ui.theme import esc, status_pill_html


def _thumbnail_for_video(video: VideoSummary) -> str | None:
    if video.thumbnail_url:
        return video.thumbnail_url
    if video.youtube_id:
        return f"https://img.youtube.com/vi/{video.youtube_id}/mqdefault.jpg"
    return None


def _render_video_card(video: VideoSummary) -> None:
    thumb = _thumbnail_for_video(video)
    status_tone = "green" if video.status == "completed" else ("rose" if video.status == "failed" else "amber")
    dur = format_timestamp(video.duration_sec) if video.duration_sec else "--:--"
    added_date = video.created_at_iso[:10] if video.created_at_iso else "-"

    with st.container(border=True):
        c_img, c_body = st.columns([1.0, 2.2], vertical_alignment="top")
        with c_img:
            if thumb:
                st.image(thumb, use_container_width=True)
            else:
                st.markdown(
                    """
                    <div style="aspect-ratio:16/9;background:#0a101d;border:1px solid rgba(148,163,184,0.2);border-radius:8px;display:flex;align-items:center;justify-content:center;color:#64748b;font-family:var(--vs-font-mono);font-size:0.74rem;">
                        UPLOADED TRANSCRIPT
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with c_body:
            st.markdown(
                f"{status_pill_html(video.status.upper(), status_tone)} "
                f"{status_pill_html(video.transcript_type, 'slate')}",
                unsafe_allow_html=True,
            )
            st.markdown(f"**{esc(video.title)}**")
            st.caption(
                f"{video.channel or 'Unspecified creator'} · Duration `{dur}` · "
                f"`{video.segment_count}` segments · Added `{added_date}`"
            )
            if video.error_message:
                st.error(video.error_message)


def render_library_tab(
    repository: VideoRepository,
    *,
    pipeline: IngestionPipeline | None = None,
    session_factory: sessionmaker[Session] | None = None,
    settings: Settings | None = None,
    active_workspace_id: str | None = None,
) -> None:
    """Display workspace video library, transcript browser, URL ingestion, fallback upload, and indexing."""
    cfg = settings or get_settings()
    st.markdown("## Video Library & Ingestion")
    st.caption(
        "Browse ingested video sources, inspect timestamped transcript segments, add YouTube URLs, or upload fallback files."
    )

    tab_browse, tab_add_url, tab_upload, tab_search = st.tabs(
        [
            "Library Browser",
            "Add YouTube URL",
            "Upload Transcript Fallback",
            "Segment Search & Indexing",
        ]
    )

    with tab_browse:
        selected_ws_id = active_workspace_id
        list_ws = getattr(repository, "list_workspaces", None)
        if callable(list_ws):
            try:
                workspaces = list_ws()
            except VidScopeError as exc:
                st.error(exc.message)
                return
            if workspaces:
                ws_labels = {
                    ws.id: f"{ws.name} (Default)" if ws.is_default else ws.name
                    for ws in workspaces
                }
                ws_ids = [ws.id for ws in workspaces]
                default_idx = ws_ids.index(selected_ws_id) if selected_ws_id in ws_ids else 0
                selected_ws_id = st.selectbox(
                    "Library Workspace",
                    options=ws_ids,
                    index=default_idx,
                    format_func=lambda wid: ws_labels.get(wid, wid),
                    key="library_workspace_select",
                )

        try:
            videos = repository.list_videos(workspace_id=selected_ws_id, limit=100)
            jobs = repository.list_ingestion_jobs(limit=20)
        except VidScopeError as exc:
            st.error(exc.message)
            return

        if not videos:
            st.info(
                "No videos ingested in this workspace yet. Switch to the **Add YouTube URL** or **Upload Transcript Fallback** tab to begin."
            )
        else:
            f1, f2, f3 = st.columns([2.2, 1.2, 1.2])
            with f1:
                search_text = st.text_input(
                    "Filter library",
                    placeholder="Search title, channel, or YouTube ID...",
                    key="library_filter_text",
                )
            with f2:
                sources = sorted({v.source_type for v in videos})
                source_filter = st.selectbox(
                    "Source Type",
                    options=["All"] + sources,
                    key="library_filter_source",
                )
            with f3:
                statuses = sorted({v.status for v in videos})
                status_filter = st.selectbox(
                    "Status",
                    options=["All"] + statuses,
                    key="library_filter_status",
                )

            filtered = videos
            if search_text.strip():
                q = search_text.strip().lower()
                filtered = [
                    v
                    for v in filtered
                    if q in v.title.lower()
                    or q in (v.channel or "").lower()
                    or q in (v.youtube_id or "").lower()
                ]
            if source_filter != "All":
                filtered = [v for v in filtered if v.source_type == source_filter]
            if status_filter != "All":
                filtered = [v for v in filtered if v.status == status_filter]

            if not filtered:
                st.warning("No videos match the current search or filter criteria.")
            else:
                cols = st.columns(2, gap="medium")
                for idx, vid in enumerate(filtered):
                    with cols[idx % 2]:
                        _render_video_card(vid)

                st.divider()
                options = {f"{v.title} ({v.segment_count} segments)": v for v in filtered}
                selected_label = st.selectbox(
                    "Inspect Video Transcript & Timestamp Navigation",
                    list(options.keys()),
                    key="library_inspect_video_select",
                )
                selected = options[selected_label]

                col_info, col_del = st.columns([4, 1])
                with col_info:
                    if selected.canonical_url:
                        st.markdown(
                            f"**Source:** [{selected.canonical_url}]({selected.canonical_url}) · Added `{selected.created_at_iso[:10]}`"
                        )
                    else:
                        st.caption(
                            f"Source Key: `{selected.source_key}` · Added `{selected.created_at_iso[:10]}`"
                        )
                    if selected.error_message:
                        st.error(f"Recorded ingestion error: {selected.error_message}")
                with col_del:
                    if st.button("Delete Video", key=f"del_{selected.id}"):
                        repository.delete_video(selected.id)
                        st.success(f"Deleted '{selected.title}'.")
                        st.rerun()

                segments = repository.get_segments(selected.id)
                render_segment_browser(
                    segments,
                    youtube_id=selected.youtube_id,
                    widget_key=f"library_{selected.id}",
                    max_rows=300,
                )

        with st.expander(f"Ingestion Audit Log ({len(jobs)} recent jobs)", expanded=False):
            if not jobs:
                st.caption("No ingestion jobs recorded yet.")
            else:
                job_rows = [
                    {
                        "Source": j.source_type,
                        "Input": j.source_input,
                        "Status": j.status,
                        "Progress %": j.progress_percent,
                        "Error Code": j.error_code or "-",
                        "Message": j.error_message or j.stage_message or "-",
                        "Started": j.started_at_iso,
                    }
                    for j in jobs
                ]
                st.dataframe(job_rows, width="stretch", hide_index=True)

    with tab_add_url:
        if pipeline is not None:
            render_youtube_ingestion_tab(pipeline)
        else:
            st.info("Ingestion pipeline unavailable in this view context.")

    with tab_upload:
        if pipeline is not None:
            render_fallback_upload_tab(pipeline)
        else:
            st.info("Upload pipeline unavailable in this view context.")

    with tab_search:
        if session_factory is not None:
            render_search_tab(
                repository=repository,
                session_factory=session_factory,
                settings=cfg,
            )
        else:
            st.info("Search index unavailable without database session factory.")
