"""Streamlit library browser for ingested videos and ingestion job audit logs."""

from __future__ import annotations

import streamlit as st

from vidscope.core.exceptions import VidScopeError
from vidscope.db.repository import VideoRepository
from vidscope.ingestion.validator import format_timestamp
from vidscope.ui.components import render_segment_browser


def render_library_tab(repository: VideoRepository) -> None:
    """Display stored videos, timestamped segments, and recent ingestion jobs."""
    st.subheader("Ingested Video Library (Neon PostgreSQL)")

    selected_ws_id: str | None = None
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
            selected_ws_id = st.selectbox(
                "Library Workspace",
                options=[ws.id for ws in workspaces],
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
        st.info("No videos ingested yet. Use the YouTube URL or Upload Fallback tab to begin.")
    else:
        summary_rows = [
            {
                "Title": v.title,
                "Channel": v.channel or "-",
                "Duration": format_timestamp(v.duration_sec),
                "Source": v.source_type,
                "Transcript": v.transcript_type,
                "Language": v.language or "-",
                "Segments": v.segment_count,
                "Status": v.status,
            }
            for v in videos
        ]
        st.dataframe(summary_rows, width="stretch", hide_index=True)

        options = {f"{v.title} ({v.segment_count} segments)": v for v in videos}
        selected_label = st.selectbox("Inspect Video Segments", list(options.keys()))
        selected = options[selected_label]

        col_info, col_del = st.columns([4, 1])
        with col_info:
            if selected.canonical_url:
                st.markdown(f"**Source:** [{selected.canonical_url}]({selected.canonical_url})")
            else:
                st.caption(f"Source Key: `{selected.source_key}`")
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

    with st.expander(f"Recent Ingestion Jobs ({len(jobs)})", expanded=False):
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
