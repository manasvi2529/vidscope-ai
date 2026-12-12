"""Deterministic offline unit tests for Phase 3B RetrievalEvaluator."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from vidscope.answering.evidence_retriever import ScopedEvidenceBundle
from vidscope.answering.models import EvidenceItem
from vidscope.db.repository import VideoSummary
from vidscope.evaluation.dataset_loader import load_dataset
from vidscope.evaluation.models import (
    AnnotationStatus,
    DifficultyLevel,
    EvaluationCategory,
    EvaluationDataset,
    EvaluationError,
    EvaluationExample,
    RetrievalMethod,
    RetrievalResult,
)
from vidscope.evaluation.retrieval_evaluator import (
    RetrievalEvaluationReport,
    RetrievalEvaluator,
    RetrievalExampleEvaluation,
    RetrievalSkipReason,
    retrieval_result_from_evidence_bundle,
    retrieval_result_from_search_results,
)
from vidscope.evaluation.retrieval_metrics import evaluate_retrieval_metrics
from vidscope.retrieval.models import SearchMode, SearchResult

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATASETS_DIR = _REPO_ROOT / "eval" / "datasets"


def _make_example(
    example_id: str,
    *,
    relevant_segment_ids: list[int] | None = None,
    relevance_grades: dict[int, int] | None = None,
    selected_video_ids: list[str] | None = None,
    annotation_status: AnnotationStatus = AnnotationStatus.VERIFIED_NEON_EVIDENCE,
    category: EvaluationCategory = EvaluationCategory.SINGLE_VIDEO_FACTUAL,
    difficulty: DifficultyLevel = DifficultyLevel.MEDIUM,
) -> EvaluationExample:
    rel_ids = list(relevant_segment_ids) if relevant_segment_ids is not None else []
    return EvaluationExample(
        example_id=example_id,
        question=f"Synthetic retrieval question for {example_id}",
        category=category,
        difficulty=difficulty,
        dataset_version="1.1.0",
        selected_video_ids=selected_video_ids if selected_video_ids is not None else ["vid-1"],
        relevant_segment_ids=rel_ids,
        relevance_grades=relevance_grades or {},
        expected_abstention=not rel_ids,
        annotation_status=annotation_status,
    )


def _make_dataset(examples: list[EvaluationExample], *, dataset_id: str = "synth_ds") -> EvaluationDataset:
    return EvaluationDataset(
        dataset_id=dataset_id,
        version="1.1.0",
        description="Synthetic retrieval evaluator test fixture.",
        created_at="2026-12-10T22:00:00Z",
        examples=examples,
    )


def _make_search_result(
    segment_id: int,
    *,
    score: float = 0.85,
    video_id: str = "vid-1",
    workspace_id: str = "ws-1",
    match_source: str = "hybrid",
) -> SearchResult:
    return SearchResult(
        segment_id=segment_id,
        video_id=video_id,
        workspace_id=workspace_id,
        youtube_id="aircAruvnKk",
        video_title="Chapter 1",
        channel="3Blue1Brown",
        cleaned_text=f"Segment {segment_id} text.",
        start_sec=10.0,
        end_sec=14.0,
        score=score,
        semantic_score=score,
        keyword_score=0.2,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=score,
        match_source=match_source,
    )


def _make_evidence_bundle(
    segment_ids: list[int],
    *,
    workspace_id: str = "ws-1",
    video_id: str = "vid-1",
) -> ScopedEvidenceBundle:
    video = VideoSummary(
        id=video_id,
        workspace_id=workspace_id,
        source_key=f"youtube:{video_id}",
        youtube_id="aircAruvnKk",
        source_type="youtube",
        canonical_url="https://www.youtube.com/watch?v=aircAruvnKk",
        title="Chapter 1",
        channel="3Blue1Brown",
        duration_sec=1120,
        language="en",
        transcript_type="youtube",
        has_timestamps=True,
        status="completed",
        segment_count=286,
        created_at_iso="2026-12-10T00:00:00Z",
    )
    items = [
        EvidenceItem(
            evidence_id=f"E{idx}",
            segment_id=seg_id,
            video_id=video_id,
            workspace_id=workspace_id,
            youtube_id="aircAruvnKk",
            video_title="Chapter 1",
            channel="3Blue1Brown",
            cleaned_text=f"Text {seg_id}",
            start_sec=10.0,
            end_sec=14.0,
            score=0.03,
            semantic_score=0.8,
            keyword_score=0.4,
            semantic_rank=idx,
            keyword_rank=idx,
            rrf_score=0.03,
            match_source="hybrid",
            inclusion_reason="Synthetic bundle item",
            timestamp_label="00:10",
            timestamp_url="https://www.youtube.com/watch?v=aircAruvnKk&t=10",
        )
        for idx, seg_id in enumerate(segment_ids, start=1)
    ]
    return ScopedEvidenceBundle(
        workspace_id=workspace_id,
        selected_videos=[video],
        video_labels={video_id: "Chapter 1"},
        evidence_items=items,
        contributing_video_ids=[video_id] if items else [],
        non_contributing_video_ids=[] if items else [video_id],
    )


def test_perfect_and_completely_incorrect_rankings() -> None:
    evaluator = RetrievalEvaluator()
    ex = _make_example(
        "EX-PERF",
        relevant_segment_ids=[101, 102],
        relevance_grades={101: 2, 102: 1},
    )

    perfect_res = RetrievalResult(
        example_id="EX-PERF",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[101, 102],
        latency_ms=12.5,
    )
    perf_eval = evaluator.evaluate_example(ex, perfect_res, k_values=(1, 2, 5))
    assert isinstance(perf_eval, RetrievalExampleEvaluation)
    assert perf_eval.mrr == pytest.approx(1.0)
    assert perf_eval.recall_at_k == {1: pytest.approx(0.5), 2: pytest.approx(1.0), 5: pytest.approx(1.0)}
    assert perf_eval.capped_recall_at_k == {1: pytest.approx(1.0), 2: pytest.approx(1.0), 5: pytest.approx(1.0)}
    assert perf_eval.precision_at_k == {1: pytest.approx(1.0), 2: pytest.approx(1.0), 5: pytest.approx(0.4)}
    assert perf_eval.ndcg_at_k[2] == pytest.approx(1.0)
    assert perf_eval.matched_segment_ids == [101, 102]
    assert perf_eval.latency_ms == 12.5

    wrong_res = RetrievalResult(
        example_id="EX-PERF",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[901, 902, 903],
    )
    wrong_eval = evaluator.evaluate_example(ex, wrong_res, k_values=(1, 3))
    assert wrong_eval.mrr == 0.0
    assert wrong_eval.recall_at_k == {1: 0.0, 3: 0.0}
    assert wrong_eval.capped_recall_at_k == {1: 0.0, 3: 0.0}
    assert wrong_eval.precision_at_k == {1: 0.0, 3: 0.0}
    assert wrong_eval.ndcg_at_k == {1: 0.0, 3: 0.0}
    assert wrong_eval.matched_relevant_count == 0
    assert wrong_eval.unique_retrieved_count == 3


def test_partial_ranking_duplicate_ids_and_empty_retrieved_results() -> None:
    evaluator = RetrievalEvaluator()
    ex = _make_example("EX-DUP", relevant_segment_ids=[10, 20, 30, 40])

    # Raw duplicates [99, 99, 10, 99, 20] -> deduped [99, 10, 20]
    # Relevant hits in deduped top-2: [10] (rank 2 -> MRR = 0.5, Recall@2 = 1/4 = 0.25, CappedRecall@2 = 1/2 = 0.5, P@2 = 0.5)
    # Relevant hits in deduped top-3: [10, 20] -> Recall@3 = 2/4 = 0.5, CappedRecall@3 = 2/3, P@3 = 2/3
    dup_res = RetrievalResult(
        example_id="EX-DUP",
        retrieval_method=RetrievalMethod.SEMANTIC,
        retrieved_segment_ids=[99, 99, 10, 99, 20],
    )
    eval_dup = evaluator.evaluate_example(ex, dup_res, k_values=(2, 3))
    assert eval_dup.raw_retrieved_count == 5
    assert eval_dup.unique_retrieved_count == 3
    assert eval_dup.deduplicated_retrieved_segment_ids == [99, 10, 20]
    assert eval_dup.matched_segment_ids == [10, 20]
    assert eval_dup.mrr == pytest.approx(0.5)
    assert eval_dup.recall_at_k[2] == pytest.approx(0.25)
    assert eval_dup.capped_recall_at_k[2] == pytest.approx(0.5)
    assert eval_dup.precision_at_k[2] == pytest.approx(0.5)
    assert eval_dup.recall_at_k[3] == pytest.approx(0.5)
    assert eval_dup.capped_recall_at_k[3] == pytest.approx(2.0 / 3.0)
    assert eval_dup.precision_at_k[3] == pytest.approx(2.0 / 3.0)

    # Empty retrieved IDs still evaluate cleanly to 0.0 without crashing
    empty_res = RetrievalResult(
        example_id="EX-DUP",
        retrieval_method=RetrievalMethod.KEYWORD,
        retrieved_segment_ids=[],
    )
    eval_empty = evaluator.evaluate_example(ex, empty_res, k_values=(1, 5))
    assert eval_empty.raw_retrieved_count == 0
    assert eval_empty.unique_retrieved_count == 0
    assert eval_empty.mrr == 0.0
    assert eval_empty.recall_at_k[5] == 0.0
    assert eval_empty.ndcg_at_k[5] == 0.0


def test_relevance_grade_sensitive_ndcg_hand_calculated() -> None:
    evaluator = RetrievalEvaluator()
    ex = _make_example(
        "EX-GRADE",
        relevant_segment_ids=[101, 102],
        relevance_grades={101: 2, 102: 1},
    )
    # Better order: [101 (grade 2), 102 (grade 1)] -> nDCG@2 = 1.0
    good = RetrievalResult(
        example_id="EX-GRADE",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[101, 102],
    )
    # Swapped order: [102 (grade 1), 101 (grade 2)]
    # DCG@2  = (2^1 - 1)/log2(2) + (2^2 - 1)/log2(3) = 1.0 + 3 / log2(3)
    # IDCG@2 = (2^2 - 1)/log2(2) + (2^1 - 1)/log2(3) = 3.0 + 1 / log2(3)
    swapped = RetrievalResult(
        example_id="EX-GRADE",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[102, 101],
    )
    good_eval = evaluator.evaluate_example(ex, good, k_values=(1, 2))
    swapped_eval = evaluator.evaluate_example(ex, swapped, k_values=(1, 2))

    expected_k1 = 1.0 / 3.0
    expected_k2 = (1.0 + 3.0 / math.log2(3)) / (3.0 + 1.0 / math.log2(3))
    assert good_eval.ndcg_at_k[2] == pytest.approx(1.0)
    assert swapped_eval.ndcg_at_k[1] == pytest.approx(expected_k1)
    assert swapped_eval.ndcg_at_k[2] == pytest.approx(expected_k2)
    assert good_eval.ndcg_at_k[2] > swapped_eval.ndcg_at_k[2]


def test_pending_examples_and_empty_relevance_sets_skipped_cleanly() -> None:
    evaluator = RetrievalEvaluator()
    ex_eval = _make_example("Q-EVAL", relevant_segment_ids=[10, 20])
    ex_empty = _make_example(
        "Q-EMPTY",
        relevant_segment_ids=[],
        category=EvaluationCategory.ABSENT_INFORMATION,
    )
    ex_pending = _make_example(
        "Q-PENDING",
        relevant_segment_ids=[],
        category=EvaluationCategory.CANDIDATE_CONTRADICTION,
        annotation_status=AnnotationStatus.NEEDS_ANNOTATION,
    )
    ds = _make_dataset([ex_eval, ex_empty, ex_pending])

    # evaluate_example rejects pending and empty-relevance directly
    with pytest.raises(EvaluationError, match="needs_annotation"):
        evaluator.evaluate_example(
            ex_pending,
            RetrievalResult(example_id="Q-PENDING", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[1]),
        )
    with pytest.raises(EvaluationError, match="empty relevant_segment_ids"):
        evaluator.evaluate_example(
            ex_empty,
            RetrievalResult(example_id="Q-EMPTY", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[1]),
        )

    # Batch evaluation skips both cleanly, even if retrieved hits exist for Q-EMPTY and Q-PENDING
    report = evaluator.evaluate_dataset(
        ds,
        [
            RetrievalResult(example_id="Q-EVAL", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[99, 10]),
            RetrievalResult(example_id="Q-EMPTY", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[55, 56]),
            RetrievalResult(example_id="Q-PENDING", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[77]),
        ],
        k_values=(1, 2),
        workspace_id="ws-1",
    )

    assert isinstance(report, RetrievalEvaluationReport)
    assert report.total_examples == 3
    assert report.evaluated_count == 1
    assert report.skipped_count == 2
    assert report.skipped_by_reason == {"empty_relevance_set": 1, "pending_annotation": 1}
    assert report.skipped_examples[0].reason == RetrievalSkipReason.EMPTY_RELEVANCE_SET
    assert report.skipped_examples[0].retrieved_segment_count == 2
    assert report.skipped_examples[1].reason == RetrievalSkipReason.PENDING_ANNOTATION
    assert report.skipped_examples[1].retrieved_segment_count == 1
    assert report.aggregate_metrics["mrr"].value == pytest.approx(0.5)
    assert report.aggregate_metrics["recall@2"].value == pytest.approx(0.5)
    assert report.is_offline_evaluation is True


def test_missing_retrieval_results_raise_or_skip_explicitly() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10])
    ex2 = _make_example("Q2", relevant_segment_ids=[20])
    ds = _make_dataset([ex1, ex2])

    partial_results = [
        RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10])
    ]

    with pytest.raises(EvaluationError, match="Missing retrieval result.*Q2"):
        evaluator.evaluate_dataset(ds, partial_results, k_values=(1,))

    report = evaluator.evaluate_dataset(
        ds,
        partial_results,
        k_values=(1,),
        missing_result_policy="skip",
    )
    assert report.total_examples == 2
    assert report.evaluated_count == 1
    assert report.skipped_count == 1
    assert report.skipped_by_reason == {"missing_retrieval_result": 1}
    assert report.skipped_examples[0].example_id == "Q2"
    assert report.skipped_examples[0].reason == RetrievalSkipReason.MISSING_RETRIEVAL_RESULT
    assert report.aggregate_metrics["recall@1"].value == pytest.approx(1.0)

    # All eligible missing with skip policy yields 0.0 safely
    all_skipped = evaluator.evaluate_dataset(ds, [], k_values=(1,), missing_result_policy="skip")
    assert all_skipped.evaluated_count == 0
    assert all_skipped.skipped_count == 2
    assert all_skipped.aggregate_metrics["mrr"].value == 0.0
    assert all_skipped.aggregate_metrics["recall@1"].value == 0.0


def test_invalid_inputs_scope_violations_and_malformed_results_raise_errors() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10], selected_video_ids=["vid-1"])
    ds = _make_dataset([ex1])

    # Malformed segment ID constructed bypassing Pydantic construction must still be rejected
    forged = RetrievalResult.model_construct(
        example_id="Q1",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[0, -5],
    )
    with pytest.raises(EvaluationError, match="Malformed retrieved segment ID"):
        evaluator.evaluate_example(ex1, forged, k_values=(1,))

    # Boolean segment ID inside model_construct rejected
    bool_forged = RetrievalResult.model_construct(
        example_id="Q1",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[True],  # type: ignore[list-item]
    )
    with pytest.raises(EvaluationError, match="Malformed retrieved segment ID"):
        evaluator.evaluate_example(ex1, bool_forged, k_values=(1,))

    # Invalid SearchResult segment_id caught in adapter
    with pytest.raises(EvaluationError, match="Malformed SearchResult"):
        retrieval_result_from_search_results(
            "Q1",
            [_make_search_result(-1)],
            retrieval_method=SearchMode.HYBRID,
        )

    # Workspace isolation violation on SearchResult adapter
    with pytest.raises(EvaluationError, match="Workspace isolation violation"):
        evaluator.evaluate_dataset(
            ds,
            {"Q1": [_make_search_result(10, workspace_id="ws-other")]},
            workspace_id="ws-1",
        )

    # Video filter violation on SearchResult and ScopedEvidenceBundle adapters
    with pytest.raises(EvaluationError, match="Video filter violation"):
        evaluator.evaluate_dataset(
            ds,
            {"Q1": [_make_search_result(10, video_id="vid-unselected")]},
            workspace_id="ws-1",
        )

    leaked_bundle = _make_evidence_bundle([10], workspace_id="ws-1", video_id="vid-unselected")
    with pytest.raises(EvaluationError, match="Video filter violation"):
        retrieval_result_from_evidence_bundle(
            "Q1",
            leaked_bundle,
            expected_workspace_id="ws-1",
            allowed_video_ids=["vid-1"],
        )

    # Unknown example_id rejected (never silently dropped)
    with pytest.raises(EvaluationError, match="unknown example_id"):
        evaluator.evaluate_dataset(
            ds,
            [
                RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10]),
                RetrievalResult(example_id="Q-BOGUS", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10]),
            ],
        )

    # Duplicate RetrievalResult rejected
    with pytest.raises(EvaluationError, match="Duplicate RetrievalResult"):
        evaluator.evaluate_dataset(
            ds,
            [
                RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10]),
                RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10]),
            ],
        )

    # Empty k_values / invalid K rejected
    with pytest.raises(EvaluationError, match="k_values"):
        evaluator.evaluate_example(
            ex1,
            RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10]),
            k_values=(),
        )
    with pytest.raises(ValueError, match="Cutoff k"):
        evaluator.evaluate_example(
            ex1,
            RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10]),
            k_values=(1, 0),
        )


def test_mixed_retrieval_methods_rejected_by_default_and_production_adapters_work() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10])
    ex2 = _make_example("Q2", relevant_segment_ids=[20])
    ds = _make_dataset([ex1, ex2])

    mixed = [
        RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.SEMANTIC, retrieved_segment_ids=[10]),
        RetrievalResult(example_id="Q2", retrieval_method=RetrievalMethod.KEYWORD, retrieved_segment_ids=[20]),
    ]
    with pytest.raises(EvaluationError, match="Mixed retrieval_method"):
        evaluator.evaluate_dataset(ds, mixed, k_values=(1,))

    # Override allowed when caller explicitly requests mixed inspection
    report = evaluator.evaluate_dataset(ds, mixed, k_values=(1,), allow_mixed_methods=True)
    assert report.retrieval_method is None
    assert report.evaluated_count == 2
    assert report.aggregate_metrics["mrr"].value == pytest.approx(1.0)

    # Production SearchResult & ScopedEvidenceBundle adapter integration (also strict-mode compatible)
    adapted_report = evaluator.evaluate_dataset(
        ds,
        {
            "Q1": [_make_search_result(10, video_id="vid-1", workspace_id="ws-1")],
            "Q2": _make_evidence_bundle([99, 20], workspace_id="ws-1", video_id="vid-1"),
        },
        k_values=(1, 2),
        retrieval_method=RetrievalMethod.HYBRID,
        workspace_id="ws-1",
        require_verified_scope=True,
    )
    assert adapted_report.evaluated_count == 2
    assert adapted_report.scope_validated is True
    assert adapted_report.verified_scope_count == 2
    assert adapted_report.unverified_scope_count == 0
    assert adapted_report.requested_workspace_id == "ws-1"
    assert adapted_report.verified_workspace_id == "ws-1"
    assert adapted_report.workspace_id == "ws-1"
    assert adapted_report.aggregate_metrics["mrr"].value == pytest.approx(0.75)
    assert adapted_report.aggregate_metrics["recall@2"].value == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("dataset_name", "expected_total", "expected_evaluable", "expected_pending", "expected_empty"),
    [
        ("vidscope_gold_v1.json", 14, 12, 1, 1),
        ("vidscope_contradictions_v1.json", 6, 4, 1, 1),
        ("vidscope_kg_gold_v1.json", 6, 5, 1, 0),
    ],
)
def test_evaluator_across_all_committed_v1_1_datasets_matches_phase1_and_is_deterministic(
    dataset_name: str,
    expected_total: int,
    expected_evaluable: int,
    expected_pending: int,
    expected_empty: int,
) -> None:
    """Validate evaluator accounting, determinism, and Phase 1 parity using synthetic test inputs."""
    dataset = load_dataset(_DATASETS_DIR / dataset_name)
    evaluator = RetrievalEvaluator()

    # Construct deterministic synthetic RetrievalResult fixtures from verified gold segment IDs
    # (even-indexed evaluable items return reversed relevant list; odd-indexed return exact relevant list).
    synthetic_results: list[RetrievalResult] = []
    phase1_examples: list[EvaluationExample] = []
    phase1_results: list[RetrievalResult] = []

    idx = 0
    for ex in dataset.examples:
        if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
            continue
        if not ex.relevant_segment_ids:
            continue
        seg_list = (
            list(ex.relevant_segment_ids)
            if idx % 2 == 0
            else list(reversed(ex.relevant_segment_ids))
        )
        res = RetrievalResult(
            example_id=ex.example_id,
            retrieval_method=RetrievalMethod.HYBRID,
            retrieved_segment_ids=seg_list,
        )
        synthetic_results.append(res)
        phase1_examples.append(ex)
        phase1_results.append(res)
        idx += 1

    report_run_1 = evaluator.evaluate_dataset(dataset, synthetic_results, k_values=(1, 3, 5))
    report_run_2 = evaluator.evaluate_dataset(dataset, synthetic_results, k_values=(1, 3, 5))

    # Exact determinism and JSON serializability
    assert report_run_1.model_dump() == report_run_2.model_dump()
    roundtrip = RetrievalEvaluationReport.model_validate_json(report_run_1.model_dump_json())
    assert roundtrip == report_run_1

    # Exact accounting
    assert report_run_1.dataset_version == "1.1.0"
    assert report_run_1.total_examples == expected_total
    assert report_run_1.evaluated_count == expected_evaluable
    assert report_run_1.skipped_count == expected_pending + expected_empty
    assert report_run_1.skipped_by_reason.get("pending_annotation", 0) == expected_pending
    assert report_run_1.skipped_by_reason.get("empty_relevance_set", 0) == expected_empty

    # Exact single-source-of-truth parity with Phase 1 evaluate_retrieval_metrics
    direct_phase1 = evaluate_retrieval_metrics(
        phase1_examples, phase1_results, k_values=(1, 3, 5)
    )
    for key, metric in direct_phase1.items():
        assert report_run_1.aggregate_metrics[key].value == pytest.approx(metric.value)
        assert report_run_1.aggregate_metrics[key].evaluated_count == metric.evaluated_count


def test_raw_retrieval_result_unverified_even_with_workspace_id_and_rejected_in_strict_mode() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10, 20], selected_video_ids=["vid-1"])
    ex_pending = _make_example(
        "Q2",
        relevant_segment_ids=[],
        annotation_status=AnnotationStatus.NEEDS_ANNOTATION,
    )
    ds = _make_dataset([ex1, ex_pending])
    raw_res = RetrievalResult(
        example_id="Q1",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[10, 99],
    )

    # Permissive mode with caller workspace_id still marks raw RetrievalResult unverified
    ex_eval = evaluator.evaluate_example(ex1, raw_res, k_values=(1, 2), workspace_id="ws-1")
    assert ex_eval.scope_validated is False
    assert ex_eval.requested_workspace_id == "ws-1"
    assert ex_eval.verified_workspace_id is None
    assert ex_eval.workspace_id is None

    # Permissive dataset report preserves requested context separately from verified scope
    report = evaluator.evaluate_dataset(
        ds,
        [raw_res],
        k_values=(1, 2),
        workspace_id="ws-1",
    )
    assert report.evaluated_count == 1
    assert report.scope_validated is False
    assert report.verified_scope_count == 0
    assert report.unverified_scope_count == 1
    assert report.requested_workspace_id == "ws-1"
    assert report.verified_workspace_id is None
    assert report.workspace_id is None
    assert any("Unverified scope warning" in note for note in report.notes)

    # Strict mode rejects raw RetrievalResult on evaluate_example and evaluate_dataset
    with pytest.raises(EvaluationError, match="Strict scope validation rejected raw RetrievalResult"):
        evaluator.evaluate_example(
            ex1,
            raw_res,
            k_values=(1, 2),
            workspace_id="ws-1",
            require_verified_scope=True,
        )
    with pytest.raises(EvaluationError, match="Strict scope validation rejected raw RetrievalResult"):
        evaluator.evaluate_dataset(
            ds,
            [raw_res],
            k_values=(1, 2),
            workspace_id="ws-1",
            require_verified_scope=True,
        )
    with pytest.raises(EvaluationError, match="Strict scope validation rejected raw RetrievalResult"):
        evaluator.evaluate_dataset(
            ds,
            {"Q1": raw_res},
            k_values=(1, 2),
            workspace_id="ws-1",
            require_verified_scope=True,
        )


def test_strict_scope_mode_requires_non_empty_expected_workspace_id() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10], selected_video_ids=["vid-1"])
    ds = _make_dataset([ex1])
    search_hits = [_make_search_result(10, video_id="vid-1", workspace_id="ws-1")]
    bundle = _make_evidence_bundle([10], workspace_id="ws-1", video_id="vid-1")

    for bad_ws in (None, "", "   "):
        with pytest.raises(EvaluationError):
            evaluator.evaluate_example(
                ex1,
                search_hits,
                k_values=(1,),
                workspace_id=bad_ws,
                require_verified_scope=True,
            )
        with pytest.raises(EvaluationError):
            evaluator.evaluate_dataset(
                ds,
                {"Q1": bundle},
                k_values=(1,),
                workspace_id=bad_ws,
                require_verified_scope=True,
            )


def test_mixed_workspace_search_results_rejected_and_missing_workspace_marked_unverified() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10], selected_video_ids=["vid-1"])
    ds = _make_dataset([ex1])
    mixed_hits = [
        _make_search_result(10, video_id="vid-1", workspace_id="ws-1"),
        _make_search_result(11, video_id="vid-1", workspace_id="ws-2"),
    ]

    with pytest.raises(EvaluationError, match="mixed workspace_id"):
        retrieval_result_from_search_results(
            "Q1",
            mixed_hits,
            expected_workspace_id=None,
            allowed_video_ids=["vid-1"],
        )
    with pytest.raises(EvaluationError, match="mixed workspace_id"):
        evaluator.evaluate_example(ex1, mixed_hits, k_values=(2,), workspace_id=None)
    with pytest.raises(EvaluationError, match="mixed workspace_id"):
        evaluator.evaluate_dataset(ds, {"Q1": mixed_hits}, k_values=(2,), workspace_id=None)

    # Consistent single-workspace SearchResult without expected workspace_id is unverified
    consistent_hits = [_make_search_result(10, video_id="vid-1", workspace_id="ws-1")]
    permissive_report = evaluator.evaluate_dataset(
        ds,
        {"Q1": consistent_hits},
        k_values=(1,),
        workspace_id=None,
    )
    assert permissive_report.evaluated_count == 1
    assert permissive_report.scope_validated is False
    assert permissive_report.unverified_scope_count == 1
    assert permissive_report.requested_workspace_id is None
    assert permissive_report.verified_workspace_id is None
    assert permissive_report.workspace_id is None
    assert permissive_report.example_results[0].scope_validated is False
    assert permissive_report.example_results[0].verified_workspace_id is None


def test_evidence_bundle_workspace_and_video_isolation_through_evaluator() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10], selected_video_ids=["vid-1"])
    ds = _make_dataset([ex1])

    # Bundle workspace_id mismatch vs expected workspace_id
    wrong_ws_bundle = _make_evidence_bundle([10], workspace_id="ws-other", video_id="vid-1")
    with pytest.raises(EvaluationError, match="Workspace isolation violation"):
        evaluator.evaluate_example(ex1, wrong_ws_bundle, k_values=(1,), workspace_id="ws-1")
    with pytest.raises(EvaluationError, match="Workspace isolation violation"):
        evaluator.evaluate_dataset(ds, {"Q1": wrong_ws_bundle}, k_values=(1,), workspace_id="ws-1")

    # Internally mismatched EvidenceItem workspace_id inside bundle (even with workspace_id=None)
    base_bundle = _make_evidence_bundle([10], workspace_id="ws-1", video_id="vid-1")
    tampered_item = EvidenceItem(
        evidence_id="E1",
        segment_id=10,
        video_id="vid-1",
        workspace_id="ws-evil",
        youtube_id="aircAruvnKk",
        video_title="Chapter 1",
        channel="3Blue1Brown",
        cleaned_text="Text 10",
        start_sec=10.0,
        end_sec=14.0,
        score=0.5,
        semantic_score=0.5,
        keyword_score=0.5,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.5,
        match_source="hybrid",
        inclusion_reason="tampered",
        timestamp_label="00:10",
        timestamp_url="https://www.youtube.com/watch?v=aircAruvnKk&t=10",
    )
    inconsistent_item_bundle = ScopedEvidenceBundle(
        workspace_id="ws-1",
        selected_videos=base_bundle.selected_videos,
        video_labels=base_bundle.video_labels,
        evidence_items=[tampered_item],
        contributing_video_ids=["vid-1"],
        non_contributing_video_ids=[],
    )
    with pytest.raises(EvaluationError, match="Workspace isolation violation"):
        evaluator.evaluate_dataset(
            ds,
            {"Q1": inconsistent_item_bundle},
            k_values=(1,),
            workspace_id=None,
        )

    # VideoSummary inside selected_videos belonging to another workspace rejected
    foreign_video = VideoSummary(
        id="vid-1",
        workspace_id="ws-foreign",
        source_key="youtube:vid-1",
        youtube_id="aircAruvnKk",
        source_type="youtube",
        canonical_url="https://www.youtube.com/watch?v=aircAruvnKk",
        title="Chapter 1",
        channel="3Blue1Brown",
        duration_sec=1120,
        language="en",
        transcript_type="youtube",
        has_timestamps=True,
        status="completed",
        segment_count=286,
        created_at_iso="2026-12-10T00:00:00Z",
    )
    foreign_video_bundle = ScopedEvidenceBundle(
        workspace_id="ws-1",
        selected_videos=[foreign_video],
        video_labels={"vid-1": "Chapter 1"},
        evidence_items=[],
        contributing_video_ids=[],
        non_contributing_video_ids=["vid-1"],
    )
    with pytest.raises(EvaluationError, match="Workspace isolation violation"):
        evaluator.evaluate_dataset(ds, {"Q1": foreign_video_bundle}, k_values=(1,), workspace_id="ws-1")

    # Unselected video in ScopedEvidenceBundle rejected through evaluator path
    unselected_bundle = _make_evidence_bundle([10], workspace_id="ws-1", video_id="vid-unselected")
    with pytest.raises(EvaluationError, match="Video filter violation"):
        evaluator.evaluate_example(ex1, unselected_bundle, k_values=(1,), workspace_id="ws-1")
    with pytest.raises(EvaluationError, match="Video filter violation"):
        evaluator.evaluate_dataset(ds, {"Q1": unselected_bundle}, k_values=(1,), workspace_id="ws-1")


def test_malformed_evidence_bundle_mapping_container_and_key_rejections() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10], selected_video_ids=["vid-1"])
    ds = _make_dataset([ex1])
    base_bundle = _make_evidence_bundle([10], workspace_id="ws-1", video_id="vid-1")

    # Malformed EvidenceItem segment_id & NaN score inside ScopedEvidenceBundle
    bad_seg_item = EvidenceItem(
        evidence_id="E1",
        segment_id=-1,
        video_id="vid-1",
        workspace_id="ws-1",
        youtube_id="aircAruvnKk",
        video_title="Chapter 1",
        channel="3Blue1Brown",
        cleaned_text="Bad seg",
        start_sec=10.0,
        end_sec=14.0,
        score=0.5,
        semantic_score=0.5,
        keyword_score=0.5,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.5,
        match_source="hybrid",
        inclusion_reason="bad",
        timestamp_label="00:10",
        timestamp_url="https://www.youtube.com/watch?v=aircAruvnKk&t=10",
    )
    bad_bundle = ScopedEvidenceBundle(
        workspace_id="ws-1",
        selected_videos=base_bundle.selected_videos,
        video_labels=base_bundle.video_labels,
        evidence_items=[bad_seg_item],
        contributing_video_ids=["vid-1"],
        non_contributing_video_ids=[],
    )
    with pytest.raises(EvaluationError, match="Malformed ScopedEvidenceBundle"):
        evaluator.evaluate_dataset(ds, {"Q1": bad_bundle}, k_values=(1,), workspace_id="ws-1")

    nan_item = EvidenceItem(
        evidence_id="E1",
        segment_id=10,
        video_id="vid-1",
        workspace_id="ws-1",
        youtube_id="aircAruvnKk",
        video_title="Chapter 1",
        channel="3Blue1Brown",
        cleaned_text="NaN score",
        start_sec=10.0,
        end_sec=14.0,
        score=float("nan"),
        semantic_score=0.5,
        keyword_score=0.5,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.5,
        match_source="hybrid",
        inclusion_reason="bad",
        timestamp_label="00:10",
        timestamp_url="https://www.youtube.com/watch?v=aircAruvnKk&t=10",
    )
    nan_bundle = ScopedEvidenceBundle(
        workspace_id="ws-1",
        selected_videos=base_bundle.selected_videos,
        video_labels=base_bundle.video_labels,
        evidence_items=[nan_item],
        contributing_video_ids=["vid-1"],
        non_contributing_video_ids=[],
    )
    with pytest.raises(EvaluationError, match="Malformed ScopedEvidenceBundle"):
        retrieval_result_from_evidence_bundle("Q1", nan_bundle, expected_workspace_id="ws-1")

    blank_ws_bundle = ScopedEvidenceBundle(
        workspace_id="   ",
        selected_videos=[],
        video_labels={},
        evidence_items=[],
        contributing_video_ids=[],
        non_contributing_video_ids=[],
    )
    with pytest.raises(EvaluationError, match="Malformed ScopedEvidenceBundle"):
        evaluator.evaluate_dataset(ds, {"Q1": blank_ws_bundle}, k_values=(1,))

    # Unsupported mapping value types & mixed list containing non-SearchResult
    for bad_mapping_val in ("bad", [10], 123, [_make_search_result(10), "not_search_result"]):
        with pytest.raises(EvaluationError, match="Unsupported retrieval result type"):
            evaluator.evaluate_dataset(ds, {"Q1": bad_mapping_val}, k_values=(1,))  # type: ignore[dict-item]

    # Invalid top-level results container & invalid sequence elements
    for bad_container in ("not-a-sequence", 123, object()):
        with pytest.raises(EvaluationError, match="results must be a Sequence"):
            evaluator.evaluate_dataset(ds, bad_container, k_values=(1,))  # type: ignore[arg-type]
    with pytest.raises(EvaluationError, match="Sequence entries in results must be RetrievalResult"):
        evaluator.evaluate_dataset(ds, [object()], k_values=(1,))  # type: ignore[list-item]

    # Blank / whitespace mapping keys and duplicate normalized mapping keys
    valid_res = RetrievalResult(
        example_id="Q1",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[10],
    )
    for bad_key in ("", "   "):
        with pytest.raises(EvaluationError, match="blank example_id key"):
            evaluator.evaluate_dataset(ds, {bad_key: valid_res}, k_values=(1,))
    with pytest.raises(EvaluationError, match="Duplicate example_id key"):
        evaluator.evaluate_dataset(ds, {"Q1": valid_res, " Q1 ": valid_res}, k_values=(1,))

    # Invalid missing_result_policy
    with pytest.raises(EvaluationError, match="Invalid missing_result_policy"):
        evaluator.evaluate_dataset(ds, [valid_res], missing_result_policy="ignore")  # type: ignore[arg-type]


def test_mismatched_example_id_method_mismatch_and_duplicate_cutoffs() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10, 20])
    ds = _make_dataset([ex1])

    # Mismatched RetrievalResult.example_id
    wrong_ex_res = RetrievalResult(
        example_id="Q2",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[10],
    )
    with pytest.raises(EvaluationError, match="Mismatched RetrievalResult example_id"):
        evaluator.evaluate_example(ex1, wrong_ex_res, k_values=(1,))
    with pytest.raises(EvaluationError, match="Mismatched RetrievalResult example_id"):
        evaluator.evaluate_dataset(ds, {"Q1": wrong_ex_res}, k_values=(1,))

    # Explicit retrieval_method mismatch and unsupported method string
    sem_res = RetrievalResult(
        example_id="Q1",
        retrieval_method=RetrievalMethod.SEMANTIC,
        retrieved_segment_ids=[10],
    )
    with pytest.raises(EvaluationError, match="uses method 'semantic', expected 'hybrid'"):
        evaluator.evaluate_example(ex1, sem_res, k_values=(1,), retrieval_method=RetrievalMethod.HYBRID)
    with pytest.raises(EvaluationError, match="uses method 'semantic', expected 'hybrid'"):
        evaluator.evaluate_dataset(
            ds,
            {"Q1": sem_res},
            k_values=(1,),
            retrieval_method=RetrievalMethod.HYBRID,
        )
    with pytest.raises(EvaluationError, match="Unsupported retrieval_method"):
        evaluator.evaluate_example(ex1, sem_res, k_values=(1,), retrieval_method="dense")

    # Duplicate cutoffs (1, 1, 3) deduplicated deterministically preserving first-seen order
    dup_k_report = evaluator.evaluate_dataset(
        ds,
        [RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10, 99, 20])],
        k_values=(1, 1, 3),
    )
    ref_report = evaluator.evaluate_dataset(
        ds,
        [RetrievalResult(example_id="Q1", retrieval_method=RetrievalMethod.HYBRID, retrieved_segment_ids=[10, 99, 20])],
        k_values=(1, 3),
    )
    assert dup_k_report.k_values == [1, 3]
    assert dup_k_report.model_dump() == ref_report.model_dump()


def test_duplicate_free_partial_ranking_beyond_k_and_allow_pending_override() -> None:
    evaluator = RetrievalEvaluator()

    # Duplicate-free partial ranking: relevant hits at rank 2 (inside K=3) and rank 4 (beyond K=3)
    ex_partial = _make_example("Q-PARTIAL", relevant_segment_ids=[10, 20])
    partial_eval = evaluator.evaluate_example(
        ex_partial,
        RetrievalResult(
            example_id="Q-PARTIAL",
            retrieval_method=RetrievalMethod.HYBRID,
            retrieved_segment_ids=[99, 10, 88, 20],
        ),
        k_values=(1, 3),
    )
    assert partial_eval.raw_retrieved_count == 4
    assert partial_eval.unique_retrieved_count == 4
    assert partial_eval.mrr == pytest.approx(0.5)
    assert partial_eval.recall_at_k[1] == pytest.approx(0.0)
    assert partial_eval.recall_at_k[3] == pytest.approx(0.5)
    assert partial_eval.capped_recall_at_k[3] == pytest.approx(0.5)
    assert partial_eval.precision_at_k[3] == pytest.approx(1.0 / 3.0)

    # Single relevant item strictly beyond K=3 (at rank 4): @3 scores 0.0 while MRR scores 0.25
    ex_beyond = _make_example("Q-BEYOND", relevant_segment_ids=[10])
    beyond_eval = evaluator.evaluate_example(
        ex_beyond,
        RetrievalResult(
            example_id="Q-BEYOND",
            retrieval_method=RetrievalMethod.HYBRID,
            retrieved_segment_ids=[99, 88, 77, 10],
        ),
        k_values=(3,),
    )
    assert beyond_eval.recall_at_k[3] == 0.0
    assert beyond_eval.capped_recall_at_k[3] == 0.0
    assert beyond_eval.precision_at_k[3] == 0.0
    assert beyond_eval.ndcg_at_k[3] == 0.0
    assert beyond_eval.mrr == pytest.approx(0.25)

    # allow_pending=True explicitly overrides NEEDS_ANNOTATION gate on evaluate_example
    ex_pending = _make_example(
        "Q-PEND",
        relevant_segment_ids=[50],
        annotation_status=AnnotationStatus.NEEDS_ANNOTATION,
    )
    pending_eval = evaluator.evaluate_example(
        ex_pending,
        RetrievalResult(
            example_id="Q-PEND",
            retrieval_method=RetrievalMethod.HYBRID,
            retrieved_segment_ids=[99, 50],
        ),
        k_values=(1, 2),
        allow_pending=True,
    )
    assert pending_eval.example_id == "Q-PEND"
    assert pending_eval.mrr == pytest.approx(0.5)
    assert pending_eval.recall_at_k == {1: 0.0, 2: pytest.approx(1.0)}
    assert pending_eval.scope_validated is False


def test_empty_search_result_sequence_strict_rejected_and_permissive_unverified() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10], selected_video_ids=["vid-1"])
    ex2 = _make_example("Q2", relevant_segment_ids=[20], selected_video_ids=["vid-1"])
    ds_single = _make_dataset([ex1])
    ds_pair = _make_dataset([ex1, ex2])

    # Strict mode rejects empty Sequence[SearchResult] in evaluate_example and evaluate_dataset
    with pytest.raises(EvaluationError, match="empty SearchResult sequence"):
        evaluator.evaluate_example(
            ex1,
            [],
            k_values=(1,),
            retrieval_method=RetrievalMethod.KEYWORD,
            workspace_id="ws-1",
            require_verified_scope=True,
        )
    with pytest.raises(EvaluationError, match="empty SearchResult sequence"):
        evaluator.evaluate_dataset(
            ds_single,
            {"Q1": []},
            k_values=(1,),
            retrieval_method=RetrievalMethod.KEYWORD,
            workspace_id="ws-1",
            require_verified_scope=True,
        )

    # Permissive mode evaluates empty Sequence[SearchResult] cleanly as 0.0, but keeps scope unverified
    ex_eval = evaluator.evaluate_example(
        ex1,
        [],
        k_values=(1, 3),
        retrieval_method=RetrievalMethod.KEYWORD,
        workspace_id="ws-1",
        require_verified_scope=False,
    )
    assert ex_eval.raw_retrieved_count == 0
    assert ex_eval.unique_retrieved_count == 0
    assert ex_eval.mrr == 0.0
    assert ex_eval.recall_at_k == {1: 0.0, 3: 0.0}
    assert ex_eval.scope_validated is False
    assert ex_eval.requested_workspace_id == "ws-1"
    assert ex_eval.verified_workspace_id is None
    assert ex_eval.workspace_id is None

    report_empty_only = evaluator.evaluate_dataset(
        ds_single,
        {"Q1": []},
        k_values=(1, 3),
        retrieval_method=RetrievalMethod.KEYWORD,
        workspace_id="ws-1",
        require_verified_scope=False,
    )
    assert report_empty_only.evaluated_count == 1
    assert report_empty_only.scope_validated is False
    assert report_empty_only.verified_scope_count == 0
    assert report_empty_only.unverified_scope_count == 1
    assert report_empty_only.requested_workspace_id == "ws-1"
    assert report_empty_only.verified_workspace_id is None
    assert report_empty_only.workspace_id is None
    assert report_empty_only.aggregate_metrics["mrr"].value == 0.0
    assert any("Unverified scope warning" in note for note in report_empty_only.notes)

    # Mixed non-empty SearchResult (verified) + empty [] (unverified) tracks exact counts cleanly
    mixed_report = evaluator.evaluate_dataset(
        ds_pair,
        {
            "Q1": [_make_search_result(10, video_id="vid-1", workspace_id="ws-1", match_source="keyword")],
            "Q2": [],
        },
        k_values=(1,),
        retrieval_method=RetrievalMethod.KEYWORD,
        workspace_id="ws-1",
        require_verified_scope=False,
    )
    assert mixed_report.evaluated_count == 2
    assert mixed_report.verified_scope_count == 1
    assert mixed_report.unverified_scope_count == 1
    assert mixed_report.scope_validated is False
    assert mixed_report.requested_workspace_id == "ws-1"
    assert mixed_report.verified_workspace_id is None
    assert mixed_report.workspace_id is None
    assert mixed_report.example_results[0].scope_validated is True
    assert mixed_report.example_results[0].verified_workspace_id == "ws-1"
    assert mixed_report.example_results[1].scope_validated is False
    assert mixed_report.example_results[1].verified_workspace_id is None


def test_zero_evidence_scoped_bundle_preserves_verified_scope_in_strict_mode() -> None:
    evaluator = RetrievalEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[10, 20], selected_video_ids=["vid-1"])
    ds = _make_dataset([ex1])

    # Production ScopedEvidenceBundle supports zero evidence hits with full workspace + video envelope
    zero_hit_bundle = _make_evidence_bundle([], workspace_id="ws-1", video_id="vid-1")
    assert zero_hit_bundle.workspace_id == "ws-1"
    assert len(zero_hit_bundle.selected_videos) == 1
    assert zero_hit_bundle.selected_videos[0].workspace_id == "ws-1"
    assert zero_hit_bundle.non_contributing_video_ids == ["vid-1"]

    ex_eval = evaluator.evaluate_example(
        ex1,
        zero_hit_bundle,
        k_values=(1, 3),
        retrieval_method=RetrievalMethod.HYBRID,
        workspace_id="ws-1",
        require_verified_scope=True,
    )
    assert ex_eval.raw_retrieved_count == 0
    assert ex_eval.unique_retrieved_count == 0
    assert ex_eval.matched_relevant_count == 0
    assert ex_eval.mrr == 0.0
    assert ex_eval.recall_at_k == {1: 0.0, 3: 0.0}
    assert ex_eval.scope_validated is True
    assert ex_eval.requested_workspace_id == "ws-1"
    assert ex_eval.verified_workspace_id == "ws-1"
    assert ex_eval.workspace_id == "ws-1"

    report = evaluator.evaluate_dataset(
        ds,
        {"Q1": zero_hit_bundle},
        k_values=(1, 3),
        retrieval_method=RetrievalMethod.HYBRID,
        workspace_id="ws-1",
        require_verified_scope=True,
    )
    assert report.evaluated_count == 1
    assert report.scope_validated is True
    assert report.verified_scope_count == 1
    assert report.unverified_scope_count == 0
    assert report.requested_workspace_id == "ws-1"
    assert report.verified_workspace_id == "ws-1"
    assert report.workspace_id == "ws-1"
    assert report.aggregate_metrics["mrr"].value == 0.0
    assert report.aggregate_metrics["recall@3"].value == 0.0

    # Zero-evidence bundle lacking selected_videos when example specifies selected_video_ids is rejected in strict mode
    empty_envelope_bundle = ScopedEvidenceBundle(
        workspace_id="ws-1",
        selected_videos=[],
        video_labels={},
        evidence_items=[],
        contributing_video_ids=[],
        non_contributing_video_ids=[],
    )
    with pytest.raises(EvaluationError, match="selected_videos and empty evidence_items"):
        evaluator.evaluate_dataset(
            ds,
            {"Q1": empty_envelope_bundle},
            k_values=(1,),
            workspace_id="ws-1",
            require_verified_scope=True,
        )
    permissive_empty_env = evaluator.evaluate_dataset(
        ds,
        {"Q1": empty_envelope_bundle},
        k_values=(1,),
        workspace_id="ws-1",
        require_verified_scope=False,
    )
    assert permissive_empty_env.scope_validated is False
    assert permissive_empty_env.unverified_scope_count == 1
    assert permissive_empty_env.verified_workspace_id is None
