"""Deterministic unit tests for versioned JSON evaluation dataset validation and loading."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from vidscope.evaluation.dataset_loader import inspect_dataset_version, load_dataset
from vidscope.evaluation.models import (
    AnnotationStatus,
    DatasetLoadError,
    DatasetValidationError,
    EvaluationCategory,
    EvaluationDataset,
)


def _valid_payload() -> dict[str, Any]:
    return {
        "dataset_id": "vidscope_test_gold",
        "version": "1.0.0",
        "description": "Synthetic validation test fixture dataset.",
        "created_at": "2026-12-10T12:00:00Z",
        "examples": [
            {
                "example_id": "EX-02",
                "question": "How many neurons are in the input layer?",
                "category": "single_video_factual",
                "difficulty": "easy",
                "dataset_version": "1.0.0",
                "selected_video_ids": ["vid-a"],
                "relevant_segment_ids": [1772, 1778],
                "relevance_grades": {"1772": 2, "1778": 1},
                "expected_answer_characteristics": {
                    "required_facts": ["784 neurons"],
                    "forbidden_claims": ["convolutional layer"],
                },
                "expected_abstention": False,
                "expected_citation_requirements": {
                    "min_citations": 1,
                    "required_video_ids": ["vid-a"],
                    "required_citation_ids": ["E1"],
                    "allow_empty_when_abstained": True,
                },
                "annotation_status": "verified_neon_evidence",
            },
            {
                "example_id": "EX-01",
                "question": "What Adam betas are recommended in the video?",
                "category": "absent_information",
                "difficulty": "easy",
                "dataset_version": "1.0.0",
                "selected_video_ids": ["vid-a", "vid-b"],
                "relevant_segment_ids": [],
                "relevance_grades": {},
                "expected_answer_characteristics": {
                    "required_facts": [],
                    "forbidden_claims": ["beta1=0.9"],
                    "notes": "Requires abstention",
                },
                "expected_abstention": True,
                "expected_citation_requirements": {
                    "min_citations": 0,
                    "required_video_ids": [],
                    "required_citation_ids": [],
                    "allow_empty_when_abstained": True,
                },
                "annotation_status": "needs_annotation",
            },
        ],
    }


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_load_valid_dataset_preserves_order_and_does_not_mutate_file(tmp_path: Path) -> None:
    payload = _valid_payload()
    file_path = _write_json(tmp_path / "valid.json", payload)
    original_text = file_path.read_text(encoding="utf-8")

    dataset = load_dataset(file_path)
    assert isinstance(dataset, EvaluationDataset)
    assert dataset.dataset_id == "vidscope_test_gold"
    assert dataset.version == "1.0.0"
    assert [ex.example_id for ex in dataset.examples] == ["EX-02", "EX-01"]
    assert dataset.examples[0].category == EvaluationCategory.SINGLE_VIDEO_FACTUAL
    assert dataset.examples[0].relevance_grades == {1772: 2, 1778: 1}
    assert dataset.examples[1].expected_abstention is True
    assert dataset.examples[1].annotation_status == AnnotationStatus.NEEDS_ANNOTATION

    version_info = inspect_dataset_version(file_path)
    assert version_info.dataset_id == "vidscope_test_gold"
    assert version_info.version == "1.0.0"
    assert version_info.example_count == 2
    assert version_info.categories == {"absent_information": 1, "single_video_factual": 1}
    assert version_info.annotation_statuses == {
        "needs_annotation": 1,
        "verified_neon_evidence": 1,
    }
    # Verify loader never alters file on disk
    assert file_path.read_text(encoding="utf-8") == original_text


def test_missing_file_and_directory_raise_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(DatasetLoadError, match="not found"):
        load_dataset(tmp_path / "does_not_exist.json")

    with pytest.raises(DatasetLoadError, match="not a file"):
        load_dataset(tmp_path)


def test_malformed_and_empty_json_files_fail_cleanly(tmp_path: Path) -> None:
    bad_json = tmp_path / "malformed.json"
    bad_json.write_text('{"dataset_id": "x", "examples": [', encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="Malformed JSON"):
        load_dataset(bad_json)

    empty_file = tmp_path / "empty.json"
    empty_file.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="empty"):
        load_dataset(empty_file)

    top_level_list = _write_json(tmp_path / "list.json", [{"example_id": "EX-1"}])
    with pytest.raises(DatasetValidationError, match="JSON object"):
        load_dataset(top_level_list)


def test_missing_required_fields_rejected(tmp_path: Path) -> None:
    payload = _valid_payload()
    del payload["examples"][0]["question"]
    file_path = _write_json(tmp_path / "missing_question.json", payload)

    with pytest.raises(DatasetValidationError, match="question"):
        load_dataset(file_path)


def test_duplicate_example_ids_rejected(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["examples"][1]["example_id"] = "EX-02"
    file_path = _write_json(tmp_path / "duplicate_ids.json", payload)

    with pytest.raises(DatasetValidationError, match="duplicate example_id.*EX-02"):
        load_dataset(file_path)


def test_invalid_annotation_status_rejected(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["examples"][0]["annotation_status"] = "auto_guessed"
    file_path = _write_json(tmp_path / "bad_status.json", payload)

    with pytest.raises(DatasetValidationError, match="annotation_status"):
        load_dataset(file_path)


def test_empty_dataset_rejected(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["examples"] = []
    file_path = _write_json(tmp_path / "empty_examples.json", payload)

    with pytest.raises(DatasetValidationError, match="at least one example"):
        load_dataset(file_path)


@pytest.mark.parametrize("bad_version", ["1.0", "v1.0.0", "01.0.0", "", "latest"])
def test_invalid_dataset_version_rejected(tmp_path: Path, bad_version: str) -> None:
    payload = copy.deepcopy(_valid_payload())
    payload["version"] = bad_version
    file_path = _write_json(tmp_path / "bad_version.json", payload)

    with pytest.raises(DatasetValidationError):
        load_dataset(file_path)


def test_dataset_and_example_version_mismatch_rejected(tmp_path: Path) -> None:
    payload = _valid_payload()
    payload["examples"][1]["dataset_version"] = "2.0.0"
    file_path = _write_json(tmp_path / "version_skew.json", payload)

    with pytest.raises(DatasetValidationError, match="does not match dataset version"):
        load_dataset(file_path)


def test_strict_type_validation_rejects_silent_malformed_coercion(tmp_path: Path) -> None:
    # Non-boolean string for expected_abstention must be rejected
    bad_bool = _valid_payload()
    bad_bool["examples"][0]["expected_abstention"] = "false"
    with pytest.raises(DatasetValidationError, match="boolean"):
        load_dataset(_write_json(tmp_path / "bad_bool.json", bad_bool))

    # Unknown extra keys must not be silently dropped
    extra_key = _valid_payload()
    extra_key["examples"][0]["expected_abstension"] = True
    with pytest.raises(DatasetValidationError):
        load_dataset(_write_json(tmp_path / "extra_key.json", extra_key))

    # Boolean inside relevant_segment_ids must not coerce True -> 1
    bool_seg = _valid_payload()
    bool_seg["examples"][0]["relevant_segment_ids"] = [True]
    bool_seg["examples"][0]["relevance_grades"] = {}
    with pytest.raises(DatasetValidationError, match="integer"):
        load_dataset(_write_json(tmp_path / "bool_seg.json", bool_seg))

    # Positive grade for segment missing from relevant_segment_ids rejected
    orphan_grade = _valid_payload()
    orphan_grade["examples"][0]["relevance_grades"] = {"9999": 2}
    with pytest.raises(DatasetValidationError, match="relevant_segment_ids"):
        load_dataset(_write_json(tmp_path / "orphan_grade.json", orphan_grade))
