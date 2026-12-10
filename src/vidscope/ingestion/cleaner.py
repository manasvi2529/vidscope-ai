"""Lossless transcript cleaning utilities preserving meaning and exact timestamps."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable

from vidscope.ingestion.models import TranscriptSegmentData

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_segment_text(raw_text: str) -> str:
    """Normalize entities and whitespace without stripping words, numbers, or punctuation."""
    unescaped = html.unescape(html.unescape(raw_text))
    normalized = unicodedata.normalize("NFKC", unescaped)
    without_zw = _ZERO_WIDTH_RE.sub("", normalized)
    return _WHITESPACE_RE.sub(" ", without_zw).strip()


def clean_segments(
    raw_items: Iterable[tuple[float | None, float | None, str]],
) -> list[TranscriptSegmentData]:
    """Clean raw `(start_sec, duration_sec, text)` tuples and drop empty cues."""
    cleaned: list[TranscriptSegmentData] = []
    for start_sec, duration_sec, raw_text in raw_items:
        text = clean_segment_text(raw_text)
        if not text:
            continue

        resolved_start = round(max(0.0, float(start_sec)), 3) if start_sec is not None else None
        resolved_duration = (
            round(max(0.0, float(duration_sec)), 3) if duration_sec is not None else None
        )
        resolved_end: float | None = None
        if resolved_start is not None and resolved_duration is not None:
            resolved_end = round(resolved_start + resolved_duration, 3)

        cleaned.append(
            TranscriptSegmentData(
                seq_idx=len(cleaned),
                start_sec=resolved_start,
                duration_sec=resolved_duration,
                end_sec=resolved_end,
                raw_text=raw_text,
                cleaned_text=text,
            )
        )
    return cleaned
