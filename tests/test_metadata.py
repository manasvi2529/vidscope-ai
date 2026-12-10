"""Unit tests for YouTube public metadata retrieval and graceful fallback."""

from __future__ import annotations

import httpx
import pytest

from vidscope.core.exceptions import VideoAccessRestrictedError, VideoUnavailableError
from vidscope.ingestion import metadata as metadata_mod
from vidscope.ingestion.validator import parse_youtube_url


def test_fetch_video_metadata_uses_oembed_and_ytdlp_duration(monkeypatch) -> None:
    parsed = parse_youtube_url("https://www.youtube.com/watch?v=aircAruvnKk")

    monkeypatch.setattr(
        metadata_mod,
        "_fetch_oembed",
        lambda url, timeout: {
            "title": "But what is a neural network?",
            "author_name": "3Blue1Brown",
            "thumbnail_url": "https://i.ytimg.com/vi/aircAruvnKk/hqdefault.jpg",
        },
    )
    monkeypatch.setattr(
        metadata_mod,
        "_fetch_ytdlp_metadata_only",
        lambda url, timeout: {"duration": 1153},
    )

    result = metadata_mod.fetch_video_metadata(parsed)
    assert result.title == "But what is a neural network?"
    assert result.channel == "3Blue1Brown"
    assert result.duration_sec == 1153
    assert result.metadata_source == "youtube_oembed+yt_dlp_metadata"


def test_fetch_video_metadata_tolerates_ytdlp_failure_when_oembed_succeeds(monkeypatch) -> None:
    parsed = parse_youtube_url("https://youtu.be/aircAruvnKk")

    monkeypatch.setattr(
        metadata_mod,
        "_fetch_oembed",
        lambda url, timeout: {"title": "Sample Video", "author_name": "Sample Channel"},
    )
    monkeypatch.setattr(metadata_mod, "_fetch_ytdlp_metadata_only", lambda url, timeout: None)

    result = metadata_mod.fetch_video_metadata(parsed)
    assert result.title == "Sample Video"
    assert result.channel == "Sample Channel"
    assert result.duration_sec is None
    assert result.metadata_source == "youtube_oembed"


def test_fetch_oembed_maps_unavailable_and_restricted_statuses(monkeypatch) -> None:
    def _mock_client_factory(status_code: int):
        class _FakeResponse:
            def __init__(self) -> None:
                self.status_code = status_code

            def json(self):
                return {}

        class _FakeClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, *args, **kwargs):
                return _FakeResponse()

        return _FakeClient

    monkeypatch.setattr(httpx, "Client", _mock_client_factory(404))
    with pytest.raises(VideoUnavailableError):
        metadata_mod._fetch_oembed("https://www.youtube.com/watch?v=aircAruvnKk", 5.0)

    monkeypatch.setattr(httpx, "Client", _mock_client_factory(403))
    with pytest.raises(VideoAccessRestrictedError):
        metadata_mod._fetch_oembed("https://www.youtube.com/watch?v=aircAruvnKk", 5.0)
