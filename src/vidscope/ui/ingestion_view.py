"""Streamlit ingestion and fallback upload views."""

from __future__ import annotations

import streamlit as st

from vidscope.core.exceptions import VidScopeError
from vidscope.ingestion.models import IngestionOutcome, IngestionProgress
from vidscope.ingestion.pipeline import IngestionPipeline
from vidscope.ingestion.validator import format_timestamp
from vidscope.ui.components import render_segment_browser


def _render_outcome(outcome: IngestionOutcome) -> None:
    """Display structured ingestion summary and timestamped segment preview."""
    status_label = "Loaded existing record" if outcome.already_existed else "Ingested newly"
    st.success(f"{status_label}: **{outcome.title}** ({outcome.segment_count} segments)")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Channel / Author", outcome.channel or "Unknown")
    col2.metric("Duration", format_timestamp(outcome.duration_sec))
    col3.metric("Language", outcome.language or "Unspecified")
    col4.metric("Transcript Source", outcome.transcript_type)

    if outcome.canonical_url:
        st.markdown(f"**Canonical Video URL:** [{outcome.canonical_url}]({outcome.canonical_url})")

    with st.expander(f"Preview Timestamped Segments ({len(outcome.segments)})", expanded=True):
        render_segment_browser(
            outcome.segments,
            youtube_id=outcome.youtube_id,
            widget_key=f"ingest_{outcome.video_db_id}",
            max_rows=200,
        )


def _workspace_picker(pipeline: IngestionPipeline, *, key: str) -> str | None:
    """Optional workspace selector defaulting cleanly when mocked or single-workspace."""
    repo = getattr(pipeline, "_repository", None)
    list_ws = getattr(repo, "list_workspaces", None)
    if not callable(list_ws):
        return None
    try:
        workspaces = list_ws()
    except Exception:
        return None
    if not workspaces:
        return None
    labels = {
        ws.id: f"{ws.name} (Default)" if ws.is_default else ws.name
        for ws in workspaces
    }
    ws_ids = [ws.id for ws in workspaces]
    active_ws = st.session_state.get("active_workspace_id")
    default_idx = ws_ids.index(active_ws) if active_ws in ws_ids else 0
    return st.selectbox(
        "Target Workspace",
        options=ws_ids,
        index=default_idx,
        format_func=lambda wid: labels.get(wid, wid),
        key=key,
    )


def render_youtube_ingestion_tab(pipeline: IngestionPipeline) -> None:
    """Render the primary YouTube URL ingestion workflow with progress tracking."""
    st.subheader("Ingest YouTube Video URL")
    st.caption(
        "Supports standard `youtube.com/watch?v=...`, `youtu.be/...`, and `youtube.com/shorts/...` URLs."
    )

    with st.form("youtube_ingest_form", clear_on_submit=False):
        raw_url = st.text_input(
            "YouTube Video URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )
        col_lang, col_ws, col_overwrite = st.columns([2, 2, 1])
        with col_lang:
            langs_input = st.text_input(
                "Preferred Transcript Languages (comma-separated)",
                value="en, en-US, en-GB",
            )
        with col_ws:
            selected_ws_id = _workspace_picker(pipeline, key="yt_ingest_workspace")
        with col_overwrite:
            overwrite = st.checkbox("Re-ingest if exists", value=False)
        submitted = st.form_submit_button("Ingest Video", type="primary")

    if submitted:
        progress_bar = st.progress(0)
        with st.status("Starting YouTube ingestion pipeline...", expanded=True) as status_box:

            def on_progress(evt: IngestionProgress) -> None:
                progress_bar.progress(max(0, min(100, evt.percent)))
                status_box.update(label=f"[{evt.stage.value}] {evt.message}")
                st.write(f"- {evt.message}")

            try:
                preferred = [x.strip() for x in langs_input.split(",") if x.strip()]
                outcome = pipeline.ingest_youtube_url(
                    raw_url,
                    workspace_id=selected_ws_id,
                    preferred_languages=preferred or None,
                    overwrite=overwrite,
                    on_progress=on_progress,
                )
                status_box.update(label="Ingestion completed", state="complete", expanded=False)
                _render_outcome(outcome)
            except VidScopeError as exc:
                status_box.update(label="Ingestion could not complete", state="error", expanded=True)
                st.error(exc.message)
                if exc.hint:
                    st.info(exc.hint)
            except Exception as exc:  # pragma: no cover - defensive UI boundary
                status_box.update(label="Unexpected error", state="error", expanded=True)
                st.error(f"Unexpected error during ingestion: {type(exc).__name__}")


def render_fallback_upload_tab(pipeline: IngestionPipeline) -> None:
    """Render the transcript file upload fallback workflow."""
    st.subheader("Transcript File Upload Fallback")
    st.caption(
        "Use this when captions are disabled, unavailable, or restricted on YouTube. "
        "Supported formats (max 5 MB): `.srt`, `.vtt`, `.txt`, `.json`."
    )

    with st.form("fallback_upload_form", clear_on_submit=False):
        uploaded_file = st.file_uploader(
            "Upload Transcript File",
            type=["srt", "vtt", "txt", "json"],
        )
        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Video Title (optional)", placeholder="Lecture 1: Transformers")
            channel = st.text_input("Channel / Speaker (optional)", placeholder="Channel Name")
        with col2:
            linked_url = st.text_input(
                "Associated YouTube URL (optional)",
                placeholder="https://www.youtube.com/watch?v=...",
            )
            language = st.text_input("Language Code (optional)", value="en")
        selected_ws_id = _workspace_picker(pipeline, key="upload_ingest_workspace")
        overwrite = st.checkbox("Overwrite existing linked video", value=False)
        submitted = st.form_submit_button("Ingest Uploaded Transcript", type="primary")

    if submitted:
        if uploaded_file is None:
            st.error("Please select a `.srt`, `.vtt`, `.txt`, or `.json` file to upload.")
            return

        progress_bar = st.progress(0)
        with st.status("Parsing uploaded transcript...", expanded=True) as status_box:

            def on_progress(evt: IngestionProgress) -> None:
                progress_bar.progress(max(0, min(100, evt.percent)))
                status_box.update(label=f"[{evt.stage.value}] {evt.message}")
                st.write(f"- {evt.message}")

            try:
                outcome = pipeline.ingest_uploaded_transcript(
                    filename=uploaded_file.name,
                    raw_bytes=uploaded_file.getvalue(),
                    workspace_id=selected_ws_id,
                    title=title,
                    channel=channel,
                    youtube_url=linked_url,
                    language=language,
                    overwrite=overwrite,
                    on_progress=on_progress,
                )
                status_box.update(label="Fallback upload stored", state="complete", expanded=False)
                _render_outcome(outcome)
            except VidScopeError as exc:
                status_box.update(label="Fallback ingestion failed", state="error", expanded=True)
                st.error(exc.message)
                if exc.hint:
                    st.info(exc.hint)
            except Exception as exc:  # pragma: no cover - defensive UI boundary
                status_box.update(label="Unexpected error", state="error", expanded=True)
                st.error(f"Unexpected error processing upload: {type(exc).__name__}")
