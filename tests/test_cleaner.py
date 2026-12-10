"""Unit tests for transcript segment cleaning and timestamp preservation."""

from __future__ import annotations

from vidscope.ingestion.cleaner import clean_segment_text, clean_segments


def test_clean_segment_text_preserves_meaning_and_decodes_entities() -> None:
    raw = "  It&amp;#39;s  99.5%   accurate\n\tand uses \u200bpgvector &quot;HNSW&quot;!  "
    assert clean_segment_text(raw) == 'It\'s 99.5% accurate and uses pgvector "HNSW"!'


def test_clean_segments_drops_empty_cues_and_preserves_timestamps() -> None:
    segments = clean_segments(
        [
            (0.5, 2.25, "Hello\nworld"),
            (2.75, 1.0, "   \n\t  "),
            (3.75, 3.5, "Step 2: 1536 dims."),
        ]
    )
    assert len(segments) == 2
    assert segments[0].seq_idx == 0
    assert segments[0].start_sec == 0.5
    assert segments[0].end_sec == 2.75
    assert segments[0].cleaned_text == "Hello world"

    assert segments[1].seq_idx == 1
    assert segments[1].start_sec == 3.75
    assert segments[1].duration_sec == 3.5
    assert segments[1].end_sec == 7.25
    assert segments[1].cleaned_text == "Step 2: 1536 dims."
