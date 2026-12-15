"""Validation tests for the versioned Phase 2 gold JSON datasets."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from vidscope.evaluation.dataset_loader import inspect_dataset_version, load_dataset
from vidscope.evaluation.models import (
    AnnotationStatus,
    DatasetValidationError,
    EvaluationCategory,
    EvaluationDataset,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATASETS_DIR = _REPO_ROOT / "eval" / "datasets"

_GOLD_DATASET_PATHS: tuple[Path, ...] = (
    _DATASETS_DIR / "vidscope_gold_v1.json",
    _DATASETS_DIR / "vidscope_contradictions_v1.json",
    _DATASETS_DIR / "vidscope_kg_gold_v1.json",
)

# Read-only verified snapshot of inspected Neon records (video UUID -> verified transcript_segments.id set).
# Captured from vidscope-ai Neon PostgreSQL on 2026-12-10 without mutations.
_VERIFIED_NEON_SNAPSHOT: dict[str, frozenset[int]] = {
    "b9aa4058-dc6a-482b-9e16-62b0e9d985c9": frozenset(
        {
            1768,
            1769,
            1772,
            1773,
            1774,
            1775,
            1778,
            1779,
            1780,
            1781,
            1782,
            1786,
            1796,
            1797,
            1858,
            1859,
            1860,
            1865,
            1885,
            1886,
            1887,
            1894,
            1895,
            1896,
            1897,
            1898,
            1914,
            1915,
            1990,
            1991,
            1992,
            1993,
            1994,
            1995,
            1996,
            1997,
            2000,
            2003,
            2004,
        }
    ),
    "3eb1aaad-9435-45a5-8967-2b09083e7296": frozenset(
        {
            2330,
            2331,
            2333,
            2334,
            2335,
            2340,
            2341,
            2363,
            2364,
            2365,
            2367,
            2371,
            2374,
            2375,
            2376,
            2377,
            2378,
            2379,
            2380,
            2410,
            2413,
            2414,
            2415,
            2416,
            2417,
            2418,
            2419,
            2420,
            2431,
            2433,
            2434,
            2446,
            2447,
            2448,
            2459,
            2460,
            2461,
            2462,
            2463,
            2472,
            2473,
            2474,
            2475,
            2476,
            2477,
            2507,
            2508,
            2517,
            2518,
            2519,
            2522,
            2523,
            2529,
            2533,
            2534,
            2536,
            2537,
            2538,
            2539,
            2540,
            2541,
            2591,
            2593,
            2594,
            2596,
            2597,
            2598,
            2602,
            2603,
            2604,
            2605,
            2608,
            2610,
        }
    ),
}


def _verified_gold_examples(dataset: EvaluationDataset):
    """Filter strictly to annotated gold examples, excluding any pending entries."""
    return [
        ex
        for ex in dataset.examples
        if ex.annotation_status != AnnotationStatus.NEEDS_ANNOTATION
    ]


@pytest.mark.parametrize(
    ("dataset_path", "expected_total", "expected_verified", "expected_pending"),
    [
        (_DATASETS_DIR / "vidscope_gold_v1.json", 14, 13, 1),
        (_DATASETS_DIR / "vidscope_contradictions_v1.json", 6, 5, 1),
        (_DATASETS_DIR / "vidscope_kg_gold_v1.json", 6, 5, 1),
    ],
)
def test_all_three_gold_datasets_load_with_expected_counts_and_versions(
    dataset_path: Path,
    expected_total: int,
    expected_verified: int,
    expected_pending: int,
) -> None:
    dataset = load_dataset(dataset_path)
    info = inspect_dataset_version(dataset_path)

    assert dataset.version == "1.1.0"
    assert info.version == "1.1.0"
    assert dataset.description.strip()
    assert len(dataset.examples) == expected_total
    assert info.example_count == expected_total

    verified = _verified_gold_examples(dataset)
    pending = [
        ex
        for ex in dataset.examples
        if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION
    ]
    assert len(verified) == expected_verified
    assert len(pending) == expected_pending


def test_example_ids_are_unique_across_all_three_gold_datasets() -> None:
    seen_global: dict[str, str] = {}
    for path in _GOLD_DATASET_PATHS:
        dataset = load_dataset(path)
        local_ids = [ex.example_id for ex in dataset.examples]
        assert len(local_ids) == len(set(local_ids))
        for ex_id in local_ids:
            assert ex_id not in seen_global, f"Duplicate ID {ex_id} in {path.name} and {seen_global[ex_id]}"
            seen_global[ex_id] = path.name


def test_all_referenced_videos_and_segments_match_verified_neon_snapshot() -> None:
    for path in _GOLD_DATASET_PATHS:
        dataset = load_dataset(path)
        for ex in dataset.examples:
            selected_set = set(ex.selected_video_ids)
            for vid in ex.selected_video_ids:
                assert vid in _VERIFIED_NEON_SNAPSHOT, f"Unknown video ID '{vid}' in {ex.example_id}"

            for req_vid in ex.expected_citation_requirements.required_video_ids:
                assert req_vid in selected_set, (
                    f"{ex.example_id}: required_video_id '{req_vid}' missing from selected_video_ids"
                )

            # Assert every segment ID is valid, belongs to an inspected source video,
            # and does not violate per-example video selection ownership.
            allowed_segments = frozenset().union(
                *(_VERIFIED_NEON_SNAPSHOT[vid] for vid in ex.selected_video_ids)
            )
            for seg_id in ex.relevant_segment_ids:
                assert seg_id > 0
                assert seg_id in allowed_segments, (
                    f"{path.name}:{ex.example_id} references segment {seg_id} outside verified snapshot for {selected_set}"
                )
            for seg_id in ex.relevance_grades:
                assert seg_id in allowed_segments


def test_pending_examples_never_counted_as_gold_and_unsupported_categories_handled_honestly() -> None:
    qa_ds = load_dataset(_DATASETS_DIR / "vidscope_gold_v1.json")
    contra_ds = load_dataset(_DATASETS_DIR / "vidscope_contradictions_v1.json")
    kg_ds = load_dataset(_DATASETS_DIR / "vidscope_kg_gold_v1.json")

    for ds in (qa_ds, contra_ds, kg_ds):
        verified_ids = {ex.example_id for ex in _verified_gold_examples(ds)}
        for ex in ds.examples:
            if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
                assert ex.example_id not in verified_ids
                # Pending placeholders must never fabricate gold segments, specs, or citation labels
                assert ex.relevant_segment_ids == []
                assert ex.expected_abstention is True
                assert ex.expected_citation_requirements.required_citation_ids == []
                assert ex.contradiction_spec is None
                assert ex.kg_spec is None

    # Candidate contradiction remains unverified on coherent 3Blue1Brown corpus (never invented)
    qa_verified_cats = {ex.category for ex in _verified_gold_examples(qa_ds)}
    assert EvaluationCategory.CANDIDATE_CONTRADICTION not in qa_verified_cats
    assert any(
        ex.category == EvaluationCategory.CANDIDATE_CONTRADICTION
        and ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION
        for ex in qa_ds.examples
    )

    contra_verified_cats = {ex.category for ex in _verified_gold_examples(contra_ds)}
    assert EvaluationCategory.CANDIDATE_CONTRADICTION not in contra_verified_cats
    assert any(
        ex.category == EvaluationCategory.CANDIDATE_CONTRADICTION
        and ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION
        for ex in contra_ds.examples
    )


def test_no_transient_prompt_citation_ids_leaked_into_gold_datasets() -> None:
    for path in _GOLD_DATASET_PATHS:
        dataset = load_dataset(path)
        for ex in dataset.examples:
            # Gold benchmark provenance relies on persistent DB segment IDs, not transient E1/E2 tags
            assert ex.expected_citation_requirements.required_citation_ids == []


def test_corrupted_gold_dataset_copy_fails_with_clear_validation_error(tmp_path: Path) -> None:
    raw = json.loads((_DATASETS_DIR / "vidscope_gold_v1.json").read_text(encoding="utf-8"))
    broken_dupe = copy.deepcopy(raw)
    broken_dupe["examples"][1]["example_id"] = broken_dupe["examples"][0]["example_id"]
    dupe_path = tmp_path / "broken_dupe.json"
    dupe_path.write_text(json.dumps(broken_dupe), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="duplicate example_id"):
        load_dataset(dupe_path)

    broken_status = copy.deepcopy(raw)
    broken_status["examples"][0]["annotation_status"] = "synthetic_fake"
    status_path = tmp_path / "broken_status.json"
    status_path.write_text(json.dumps(broken_status), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="annotation_status"):
        load_dataset(status_path)


def test_kg_and_contradiction_dataset_labels_match_domain_enums() -> None:
    from vidscope.answering.models import ContradictionLabel
    from vidscope.knowledge.models import NodeType, ProvenanceType

    valid_contra_labels = {lbl.value for lbl in ContradictionLabel}
    valid_node_types = {nt.value for nt in NodeType}
    valid_provenance_types = {pt.value for pt in ProvenanceType}

    contra_ds = load_dataset(_DATASETS_DIR / "vidscope_contradictions_v1.json")
    for ex in _verified_gold_examples(contra_ds):
        target_labels = [
            fact.split("target_label:", 1)[1].strip()
            for fact in ex.expected_answer_characteristics.required_facts
            if fact.startswith("target_label:")
        ]
        assert len(target_labels) == 1
        assert target_labels[0] in valid_contra_labels

    kg_ds = load_dataset(_DATASETS_DIR / "vidscope_kg_gold_v1.json")
    for ex in _verified_gold_examples(kg_ds):
        has_provenance_or_entity = False
        for fact in ex.expected_answer_characteristics.required_facts:
            for part in (p.strip() for p in fact.split("|")):
                if part.startswith("node_type:"):
                    has_provenance_or_entity = True
                    nt_val = part.split(":", 1)[1].strip()
                    assert nt_val in valid_node_types
                elif part.startswith("provenance:"):
                    has_provenance_or_entity = True
                    pt_val = part.split(":", 1)[1].strip()
                    assert pt_val in valid_provenance_types
        assert has_provenance_or_entity


def test_backfilled_typed_specs_and_vg13_timestamp_range_populated_cleanly() -> None:
    qa_ds = load_dataset(_DATASETS_DIR / "vidscope_gold_v1.json")
    by_id = {ex.example_id: ex for ex in qa_ds.examples}
    vg13 = by_id["VG-13"]
    assert vg13.expected_citation_requirements.expected_timestamp_range_sec == pytest.approx(
        (1055.76, 1067.4)
    )
    assert by_id["VG-01"].expected_citation_requirements.expected_timestamp_range_sec is None
    assert by_id["VG-01"].contradiction_spec is None
    assert by_id["VG-01"].kg_spec is None

    contra_ds = load_dataset(_DATASETS_DIR / "vidscope_contradictions_v1.json")
    for ex in _verified_gold_examples(contra_ds):
        assert ex.contradiction_spec is not None
        assert ex.kg_spec is None
        for sid in ex.contradiction_spec.segment_ids_a:
            assert sid in _VERIFIED_NEON_SNAPSHOT[ex.contradiction_spec.video_ids_a[0]]
        for sid in ex.contradiction_spec.segment_ids_b:
            assert sid in _VERIFIED_NEON_SNAPSHOT[ex.contradiction_spec.video_ids_b[0]]

    kg_ds = load_dataset(_DATASETS_DIR / "vidscope_kg_gold_v1.json")
    for ex in _verified_gold_examples(kg_ds):
        assert ex.kg_spec is not None
        assert ex.contradiction_spec is None
        assert len(ex.kg_spec.expected_entities) >= 2


def test_v2_expanded_multi_creator_datasets_load_and_preserve_strict_provenance() -> None:
    v2_specs = [
        ("vidscope_gold_v2.json", "2.0.0", 20, 19, 1),
        ("vidscope_contradictions_v2.json", "2.0.0", 10, 9, 1),
        ("vidscope_kg_gold_v2.json", "2.0.0", 9, 8, 1),
    ]
    for filename, exp_ver, exp_total, exp_verified, exp_pending in v2_specs:
        path = _DATASETS_DIR / filename
        assert path.exists(), f"Missing v2 dataset: {path}"
        assert inspect_dataset_version(path).version == exp_ver
        ds = load_dataset(path)
        assert ds.version == exp_ver
        assert len(ds.examples) == exp_total
        verified = [e for e in ds.examples if e.annotation_status == AnnotationStatus.VERIFIED_NEON_EVIDENCE]
        pending = [e for e in ds.examples if e.annotation_status == AnnotationStatus.NEEDS_ANNOTATION]
        assert len(verified) == exp_verified
        assert len(pending) == exp_pending
        for ex in ds.examples:
            assert ex.dataset_version == exp_ver
            assert ex.expected_citation_requirements.required_citation_ids == []

    # Verify VG-19 timestamp expectation + VG-20 multi-creator abstention + CONTRA-07..10 + KG-07..09
    gold_v2 = load_dataset(_DATASETS_DIR / "vidscope_gold_v2.json")
    gold_map = {e.example_id: e for e in gold_v2.examples}
    assert len(gold_map["VG-20"].selected_video_ids) == 5
    assert gold_map["VG-20"].expected_abstention is True
    assert gold_map["VG-20"].relevant_segment_ids == []
    assert gold_map["VG-19"].expected_citation_requirements.expected_timestamp_range_sec == pytest.approx(
        (1208.0, 1235.0)
    )

    contra_v2 = load_dataset(_DATASETS_DIR / "vidscope_contradictions_v2.json")
    for cid in ("CONTRA-07", "CONTRA-08", "CONTRA-09", "CONTRA-10"):
        ex = next(e for e in contra_v2.examples if e.example_id == cid)
        assert ex.contradiction_spec is not None

    kg_v2 = load_dataset(_DATASETS_DIR / "vidscope_kg_gold_v2.json")
    for kid in ("KG-07", "KG-08", "KG-09"):
        ex = next(e for e in kg_v2.examples if e.example_id == kid)
        assert ex.kg_spec is not None
        assert len(ex.kg_spec.expected_entities) >= 3

