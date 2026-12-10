"""Unit tests for YouTube URL validation, ID extraction, and timestamp helpers."""

from __future__ import annotations

import pytest

from vidscope.core.exceptions import InvalidYouTubeURLError
from vidscope.ingestion.validator import (
    build_timestamp_url,
    format_timestamp,
    parse_youtube_url,
)


@pytest.mark.parametrize(
    ("raw_url", "expected_id", "expected_variant", "expected_offset"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ", "standard", None),
        ("https://youtube.com/watch?feature=share&v=aircAruvnKk&t=95s", "aircAruvnKk", "standard", 95),
        ("https://m.youtube.com/watch?v=Ks-_Mh1QhMc&t=1m30s", "Ks-_Mh1QhMc", "standard", 90),
        ("https://music.youtube.com/watch?v=5qap5aO4i9A", "5qap5aO4i9A", "standard", None),
        ("youtube.com/watch?v=rfscVS0vtbw", "rfscVS0vtbw", "standard", None),
        ("https://youtu.be/rfscVS0vtbw?si=abc123&t=42", "rfscVS0vtbw", "short_link", 42),
        ("youtu.be/aircAruvnKk", "aircAruvnKk", "short_link", None),
        ("https://www.youtube.com/shorts/aqz-KE-bpKQ?feature=share", "aqz-KE-bpKQ", "shorts", None),
        ("https://youtube.com/shorts/aqz-KE-bpKQ", "aqz-KE-bpKQ", "shorts", None),
        ("https://www.youtube.com/live/5qap5aO4i9A", "5qap5aO4i9A", "live", None),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ?start=15", "dQw4w9WgXcQ", "embed", 15),
    ],
)
def test_parse_valid_youtube_urls(
    raw_url: str,
    expected_id: str,
    expected_variant: str,
    expected_offset: int | None,
) -> None:
    parsed = parse_youtube_url(raw_url)
    assert parsed.video_id == expected_id
    assert parsed.source_variant == expected_variant
    assert parsed.canonical_url == f"https://www.youtube.com/watch?v={expected_id}"
    assert parsed.start_offset_sec == expected_offset


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "not a url",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ extra",
        "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "javascript:alert(1)",
        "https://vimeo.com/123456789",
        "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
        "https://notyoutube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/playlist?list=PL1234567890",
        "https://www.youtube.com/@3blue1brown",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?v=too_short",
        "https://www.youtube.com/watch?v=way_too_long_id_123",
        "https://youtu.be/",
        "https://youtu.be/short/extra",
        "https://www.youtube.com/shorts/bad$id!",
    ],
)
def test_parse_invalid_youtube_urls(bad_url: str) -> None:
    with pytest.raises(InvalidYouTubeURLError):
        parse_youtube_url(bad_url)


def test_timestamp_formatting_and_deep_link() -> None:
    assert format_timestamp(None) == "--:--"
    assert format_timestamp(5.9) == "00:05"
    assert format_timestamp(125.0) == "02:05"
    assert format_timestamp(3665.2) == "01:01:05"
    assert build_timestamp_url("aircAruvnKk", 95.8) == "https://youtu.be/aircAruvnKk?t=95"
    assert build_timestamp_url("aircAruvnKk", None) == "https://youtu.be/aircAruvnKk"
