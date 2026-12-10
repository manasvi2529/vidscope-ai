"""Shared Streamlit UI rendering helpers for timestamped transcript views."""

from __future__ import annotations

import streamlit as st

from vidscope.ingestion.models import TranscriptSegmentData
from vidscope.ingestion.validator import build_timestamp_url, format_timestamp


def format_transcript_lines(segments: list[TranscriptSegmentData]) -> str:
    """Render timestamp-prefixed transcript text for copyable reading."""
    lines: list[str] = []
    for seg in segments:
        prefix = f"[{format_timestamp(seg.start_sec)}] " if seg.start_sec is not None else ""
        lines.append(f"{prefix}{seg.cleaned_text}")
    return "\n".join(lines)


def render_segment_browser(
    segments: list[TranscriptSegmentData],
    *,
    youtube_id: str | None,
    widget_key: str,
    max_rows: int = 300,
) -> None:
    """Render timestamped segments table and copyable full transcript preview."""
    rows = [
        {
            "#": seg.seq_idx + 1,
            "Start": format_timestamp(seg.start_sec),
            "End": format_timestamp(seg.end_sec),
            "Text": seg.cleaned_text,
            "Jump": (
                build_timestamp_url(youtube_id, seg.start_sec)
                if youtube_id and seg.start_sec is not None
                else "-"
            ),
        }
        for seg in segments[:max_rows]
    ]
    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        column_config={
            "Jump": st.column_config.LinkColumn("Jump", display_text="Open")
        },
    )
    if len(segments) > max_rows:
        st.caption(f"Showing first {max_rows} of {len(segments)} segments.")

    with st.expander("Full Timestamped Transcript Text", expanded=False):
        st.text_area(
            "Cleaned Transcript",
            value=format_transcript_lines(segments),
            height=260,
            key=f"transcript_text_{widget_key}",
            label_visibility="collapsed",
        )
