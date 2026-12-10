"""Unit tests for strict database-bound CitationValidator."""

from __future__ import annotations

import pytest

from vidscope.answering.citation_validator import CitationValidator, format_citation_label
from vidscope.answering.models import EvidenceItem
from vidscope.core.exceptions import CitationValidationError


def _evidence(
    evidence_id: str = "E1",
    *,
    segment_id: int = 101,
    video_id: str = "vid-1",
    workspace_id: str = "ws-1",
    youtube_id: str | None = "aircAruvnKk",
    video_title: str = "Neural Networks Chapter 1",
    start_sec: float | None = 522.0,
    end_sec: float | None = 535.0,
    text: str = "Each neuron holds a number between zero and one.",
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        segment_id=segment_id,
        video_id=video_id,
        workspace_id=workspace_id,
        youtube_id=youtube_id,
        video_title=video_title,
        channel="3Blue1Brown",
        cleaned_text=text,
        start_sec=start_sec,
        end_sec=end_sec,
        score=0.032,
        semantic_score=0.81,
        keyword_score=0.45,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.032,
        match_source="hybrid",
        inclusion_reason="Hybrid retrieval test evidence",
        timestamp_label="08:42",
        timestamp_url="https://youtu.be/aircAruvnKk?t=522",
    )


def test_valid_citation_resolves_db_metadata_and_display_format() -> None:
    validator = CitationValidator()
    item = _evidence()
    index = validator.build_evidence_index([item])

    citation = validator.validate_citation(
        "[e1]",
        index,
        workspace_id="ws-1",
        allowed_video_ids={"vid-1"},
        expected_video_id="vid-1",
        expected_segment_id=101,
        expected_start_sec=522.0,
        expected_end_sec=535.0,
    )

    assert citation.citation_id == "E1"
    assert citation.video_id == "vid-1"
    assert citation.segment_id == 101
    assert citation.youtube_video_id == "aircAruvnKk"
    assert citation.start_sec == 522.0
    assert citation.end_sec == 535.0
    assert citation.cited_text == "Each neuron holds a number between zero and one."
    assert citation.timestamp_url == "https://youtu.be/aircAruvnKk?t=522"
    assert citation.display_label == "[Neural Networks Chapter 1 \u2014 08:42]"
    assert format_citation_label("Demo", 65.0) == "[Demo \u2014 01:05]"


def test_unknown_evidence_id_raises_in_strict_and_rejects_in_batch() -> None:
    validator = CitationValidator()
    items = [_evidence("E1", segment_id=101)]
    index = validator.build_evidence_index(items)

    with pytest.raises(CitationValidationError, match="unknown evidence ID"):
        validator.validate_citation("E99", index, workspace_id="ws-1")

    valid, rejected = validator.validate_evidence_ids(
        ["E1", "E99"],
        items,
        workspace_id="ws-1",
        strict=False,
    )
    assert [c.citation_id for c in valid] == ["E1"]
    assert rejected == ["E99"]


def test_wrong_video_id_and_disallowed_video_raise() -> None:
    validator = CitationValidator()
    index = validator.build_evidence_index([_evidence("E1", video_id="vid-1")])

    with pytest.raises(CitationValidationError, match="video mismatch"):
        validator.validate_citation(
            "E1",
            index,
            workspace_id="ws-1",
            expected_video_id="vid-other",
        )

    with pytest.raises(CitationValidationError, match="outside the selected videos"):
        validator.validate_citation(
            "E1",
            index,
            workspace_id="ws-1",
            allowed_video_ids={"vid-2"},
        )


def test_wrong_segment_id_raises() -> None:
    validator = CitationValidator()
    index = validator.build_evidence_index([_evidence("E1", segment_id=101)])

    with pytest.raises(CitationValidationError, match="segment mismatch"):
        validator.validate_citation(
            "E1",
            index,
            workspace_id="ws-1",
            expected_segment_id=999,
        )


def test_invalid_timestamps_raise_errors() -> None:
    validator = CitationValidator()

    # Mismatch against expected DB timestamps
    good_index = validator.build_evidence_index([_evidence("E1", start_sec=10.0, end_sec=20.0)])
    with pytest.raises(CitationValidationError, match="start timestamp mismatch"):
        validator.validate_citation("E1", good_index, workspace_id="ws-1", expected_start_sec=12.0)
    with pytest.raises(CitationValidationError, match="end timestamp mismatch"):
        validator.validate_citation("E1", good_index, workspace_id="ws-1", expected_end_sec=25.0)

    # Corrupted negative or inverted timestamps on evidence itself
    neg_index = validator.build_evidence_index([_evidence("E1", start_sec=-1.0, end_sec=5.0)])
    with pytest.raises(CitationValidationError, match="Invalid start timestamp"):
        validator.validate_citation("E1", neg_index, workspace_id="ws-1")

    inv_index = validator.build_evidence_index([_evidence("E1", start_sec=50.0, end_sec=40.0)])
    with pytest.raises(CitationValidationError, match="Corrupted timestamp range"):
        validator.validate_citation("E1", inv_index, workspace_id="ws-1")


def test_duplicate_citations_are_deduplicated_by_id_and_segment() -> None:
    validator = CitationValidator()
    items = [
        _evidence("E1", segment_id=501),
        _evidence("E2", segment_id=501),  # distinct ID referencing same DB segment
        _evidence("E3", segment_id=502, start_sec=15.0, end_sec=22.0),
    ]

    valid, rejected = validator.validate_evidence_ids(
        ["E1", "[e1]", "E2", "E3", "E3"],
        items,
        workspace_id="ws-1",
    )

    assert rejected == []
    assert [c.segment_id for c in valid] == [501, 502]
    assert [c.citation_id for c in valid] == ["E1", "E3"]


def test_cross_workspace_citation_attempt_raises_even_when_non_strict() -> None:
    validator = CitationValidator()
    foreign_item = _evidence("E1", workspace_id="ws-secret")
    index = validator.build_evidence_index([foreign_item])

    with pytest.raises(CitationValidationError, match="another workspace"):
        validator.validate_citation("E1", index, workspace_id="ws-1")

    with pytest.raises(CitationValidationError, match="Cross-workspace citation rejected"):
        validator.validate_evidence_ids(["E1"], [foreign_item], workspace_id="ws-1", strict=False)
