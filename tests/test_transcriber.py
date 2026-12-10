"""Unit tests for unavailable/disabled transcripts, retry handling, and pipeline flow."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from youtube_transcript_api import _errors as yt_errors

from vidscope.core.exceptions import (
    TranscriptUnavailableError,
    VideoAccessRestrictedError,
    VideoUnavailableError,
)
from vidscope.ingestion.transcriber import extract_youtube_transcript


class _FakeTranscript:
    def __init__(self, language_code: str, is_generated: bool, snippets: list[dict]) -> None:
        self.language_code = language_code
        self.is_generated = is_generated
        self._snippets = snippets

    def fetch(self) -> list[dict]:
        return self._snippets


class _FakeTranscriptList:
    def __init__(self, tracks: list[_FakeTranscript]) -> None:
        self._tracks = tracks

    def __iter__(self):
        return iter(self._tracks)

    def find_manually_created_transcript(self, langs):
        for t in self._tracks:
            if not t.is_generated and t.language_code in langs:
                return t
        raise LookupError("No manual match")

    def find_generated_transcript(self, langs):
        for t in self._tracks:
            if t.is_generated and t.language_code in langs:
                return t
        raise LookupError("No generated match")


def test_extract_prefers_manual_over_generated_captions() -> None:
    @dataclass
    class _FakeClient:
        def list(self, video_id: str):
            return _FakeTranscriptList(
                [
                    _FakeTranscript(
                        "en",
                        True,
                        [{"text": "auto caption", "start": 0.0, "duration": 1.0}],
                    ),
                    _FakeTranscript(
                        "en",
                        False,
                        [{"text": "manual caption", "start": 1.2, "duration": 2.3}],
                    ),
                ]
            )

    result = extract_youtube_transcript("dQw4w9WgXcQ", api_client=_FakeClient())
    assert result.transcript_type == "manual_captions"
    assert result.is_generated is False
    assert result.language == "en"
    assert result.has_timestamps is True
    assert result.segments[0].cleaned_text == "manual caption"
    assert result.segments[0].start_sec == 1.2
    assert result.segments[0].end_sec == 3.5


def test_missing_and_disabled_transcripts_raise_helpful_errors() -> None:
    class _DisabledClient:
        def list(self, video_id: str):
            raise yt_errors.TranscriptsDisabled(video_id)

    with pytest.raises(TranscriptUnavailableError) as disabled_exc:
        extract_youtube_transcript("dQw4w9WgXcQ", api_client=_DisabledClient())
    assert "Transcript Upload Fallback" in str(disabled_exc.value)

    class _NoTranscriptClient:
        def list(self, video_id: str):
            raise yt_errors.NoTranscriptFound(video_id, ["en"], {})

    with pytest.raises(TranscriptUnavailableError):
        extract_youtube_transcript("dQw4w9WgXcQ", api_client=_NoTranscriptClient())

    class _UnavailableClient:
        def list(self, video_id: str):
            raise yt_errors.VideoUnavailable(video_id)

    with pytest.raises(VideoUnavailableError):
        extract_youtube_transcript("dQw4w9WgXcQ", api_client=_UnavailableClient())

    if hasattr(yt_errors, "AgeRestricted"):
        class _AgeRestrictedClient:
            def list(self, video_id: str):
                raise yt_errors.AgeRestricted(video_id)

        with pytest.raises(VideoAccessRestrictedError):
            extract_youtube_transcript("dQw4w9WgXcQ", api_client=_AgeRestrictedClient())


def test_transient_transcript_error_retries_then_succeeds() -> None:
    class _FlakyClient:
        def __init__(self) -> None:
            self.calls = 0

        def list(self, video_id: str):
            self.calls += 1
            if self.calls < 2:
                raise ConnectionError("temporary socket reset")
            return _FakeTranscriptList(
                [
                    _FakeTranscript(
                        "en",
                        False,
                        [{"text": "Recovered segment", "start": 0.0, "duration": 1.5}],
                    )
                ]
            )

    client = _FlakyClient()
    result = extract_youtube_transcript("dQw4w9WgXcQ", api_client=client)
    assert client.calls == 2
    assert result.segments[0].cleaned_text == "Recovered segment"


@pytest.mark.parametrize(
    "snippets",
    [
        [],
        [{"text": "   \n\t  ", "start": 0.0, "duration": 1.5}],
    ],
)
def test_empty_or_whitespace_transcript_raises_unavailable_error(snippets: list[dict]) -> None:
    class _EmptyTrackClient:
        def list(self, video_id: str):
            return _FakeTranscriptList([_FakeTranscript("en", False, snippets)])

    with pytest.raises(TranscriptUnavailableError):
        extract_youtube_transcript("dQw4w9WgXcQ", api_client=_EmptyTrackClient())
