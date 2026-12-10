"""Unit tests for transcript upload fallback parsers (.srt, .vtt, .txt, .json)."""

from __future__ import annotations

import json

import pytest

from vidscope.core.exceptions import TranscriptParseError
from vidscope.ingestion.fallback import parse_uploaded_transcript


def test_parse_srt_fallback_preserves_timestamps() -> None:
    srt = (
        "1\n"
        "00:00:01,000 --> 00:00:04,500\n"
        "First line of\n"
        "subtitle text.\n\n"
        "2\n"
        "00:01:05,250 --> 00:01:08,000\n"
        "Second cue here.\n"
    ).encode("utf-8")

    result = parse_uploaded_transcript("sample.srt", srt)
    assert result.transcript_type == "uploaded_srt"
    assert result.has_timestamps is True
    assert len(result.segments) == 2
    assert result.segments[0].start_sec == 1.0
    assert result.segments[0].end_sec == 4.5
    assert result.segments[0].cleaned_text == "First line of subtitle text."
    assert result.segments[1].start_sec == 65.25


def test_parse_vtt_fallback_strips_headers_and_tags() -> None:
    vtt = (
        "WEBVTT\n\n"
        "NOTE comment block\n\n"
        "0:05.000 --> 0:08.500 align:start\n"
        "<c>Hello</c> <b>world</b>!\n\n"
        "00:00:10.000 --> 00:00:12.000\n"
        "Second VTT line.\n"
    ).encode("utf-8")

    result = parse_uploaded_transcript("captions.vtt", vtt)
    assert result.transcript_type == "uploaded_vtt"
    assert result.has_timestamps is True
    assert len(result.segments) == 2
    assert result.segments[0].start_sec == 5.0
    assert result.segments[0].cleaned_text == "Hello world!"
    assert result.segments[1].start_sec == 10.0


def test_parse_timestamped_and_plain_txt_fallback() -> None:
    timestamped = b"[00:12] Welcome to VIDSCOPE.\n[01:05] Let's inspect timestamps.\n"
    res_ts = parse_uploaded_transcript("notes.txt", timestamped)
    assert res_ts.has_timestamps is True
    assert res_ts.segments[0].start_sec == 12.0
    assert res_ts.segments[0].end_sec == 65.0
    assert res_ts.segments[1].start_sec == 65.0
    assert res_ts.segments[1].end_sec is None

    plain = b"Paragraph one without timestamps.\n\nParagraph two stays untimestamped."
    res_plain = parse_uploaded_transcript("plain.txt", plain)
    assert res_plain.has_timestamps is False
    assert len(res_plain.segments) == 2
    assert res_plain.segments[0].start_sec is None
    assert res_plain.segments[1].end_sec is None


def test_parse_json_fallback() -> None:
    payload = json.dumps(
        [
            {"text": "Intro &amp; setup", "start": 0.0, "duration": 2.5},
            {"text": "Core architecture", "start": 2.5, "duration": 3.0},
        ]
    ).encode("utf-8")
    result = parse_uploaded_transcript("transcript.json", payload)
    assert result.transcript_type == "uploaded_json"
    assert result.has_timestamps is True
    assert result.segments[0].cleaned_text == "Intro & setup"
    assert result.segments[1].end_sec == 5.5


def test_parse_invalid_fallback_inputs() -> None:
    with pytest.raises(TranscriptParseError):
        parse_uploaded_transcript("empty.txt", b"   ")
    with pytest.raises(TranscriptParseError):
        parse_uploaded_transcript("bad.pdf", b"not supported")
    with pytest.raises(TranscriptParseError):
        parse_uploaded_transcript("broken.json", b"{not json")
    with pytest.raises(TranscriptParseError):
        parse_uploaded_transcript("broken.srt", b"no valid cues here")
