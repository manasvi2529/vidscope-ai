"""Deterministic offline unit tests for Phase 3C AnswerEvaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vidscope.answering.models import (
    AnswerResponse,
    AnswerStatus,
    Citation,
    EvidenceItem,
    EvidenceStrength,
    SufficiencyAssessment,
    SufficiencyState,
)
from vidscope.core.exceptions import GenerationQuotaExhaustedError
from vidscope.evaluation.answer_evaluator import (
    ANSWER_JUDGE_PROMPT_VERSION,
    AnswerAbstentionOutcome,
    AnswerEvaluationReport,
    AnswerEvaluator,
    AnswerExampleEvaluation,
    AnswerPrediction,
    AnswerSkipReason,
    CitedEvidenceRecord,
    LLMJudgeScorePayload,
    OptionalLLMAnswerJudge,
    answer_prediction_from_response,
)
from vidscope.evaluation.dataset_loader import load_dataset
from vidscope.evaluation.models import (
    AnnotationStatus,
    DifficultyLevel,
    EvaluationCategory,
    EvaluationDataset,
    EvaluationError,
    EvaluationExample,
    ExpectedAnswerCharacteristics,
    ExpectedCitationRequirements,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GOLD_DATASET_PATH = _REPO_ROOT / "eval" / "datasets" / "vidscope_gold_v1.json"


def _make_example(
    example_id: str,
    *,
    required_facts: list[str] | None = None,
    forbidden_claims: list[str] | None = None,
    expected_abstention: bool = False,
    relevant_segment_ids: list[int] | None = None,
    selected_video_ids: list[str] | None = None,
    min_citations: int = 1,
    required_video_ids: list[str] | None = None,
    required_citation_ids: list[str] | None = None,
    expected_timestamp_range_sec: tuple[float, float] | None = None,
    annotation_status: AnnotationStatus = AnnotationStatus.VERIFIED_NEON_EVIDENCE,
    category: EvaluationCategory = EvaluationCategory.SINGLE_VIDEO_FACTUAL,
) -> EvaluationExample:
    rel_segs = list(relevant_segment_ids) if relevant_segment_ids is not None else [101, 102]
    if expected_abstention and relevant_segment_ids is None:
        rel_segs = []
    return EvaluationExample(
        example_id=example_id,
        question=f"Question for {example_id}",
        category=category,
        difficulty=DifficultyLevel.MEDIUM,
        dataset_version="1.1.0",
        selected_video_ids=selected_video_ids if selected_video_ids is not None else ["vid-1"],
        relevant_segment_ids=rel_segs,
        expected_answer_characteristics=ExpectedAnswerCharacteristics(
            required_facts=required_facts or [],
            forbidden_claims=forbidden_claims or [],
        ),
        expected_abstention=expected_abstention,
        expected_citation_requirements=ExpectedCitationRequirements(
            min_citations=min_citations,
            required_video_ids=required_video_ids if required_video_ids is not None else [],
            required_citation_ids=required_citation_ids if required_citation_ids is not None else [],
            allow_empty_when_abstained=True,
            expected_timestamp_range_sec=expected_timestamp_range_sec,
        ),
        annotation_status=annotation_status,
    )


def _make_dataset(examples: list[EvaluationExample]) -> EvaluationDataset:
    return EvaluationDataset(
        dataset_id="ans_eval_synth",
        version="1.1.0",
        description="Synthetic answer evaluator fixture.",
        created_at="2026-12-10T22:25:00Z",
        examples=examples,
    )


def _make_cited_record(
    citation_id: str,
    segment_id: int,
    *,
    video_id: str = "vid-1",
    workspace_id: str | None = "ws-1",
    start_sec: float | None = 10.0,
    end_sec: float | None = 14.0,
) -> CitedEvidenceRecord:
    return CitedEvidenceRecord(
        citation_id=citation_id,
        segment_id=segment_id,
        video_id=video_id,
        workspace_id=workspace_id,
        start_sec=start_sec,
        end_sec=end_sec,
        cited_text=f"Segment {segment_id} transcript excerpt.",
        timestamp_url=f"https://www.youtube.com/watch?v=aircAruvnKk&t={int(start_sec or 0)}",
    )


def test_correct_partial_and_incorrect_answers_with_lexical_fact_guards() -> None:
    evaluator = AnswerEvaluator()
    ex = _make_example(
        "Q1",
        required_facts=[
            "28x28 input image corresponds to 784 input neurons",
            "grayscale value ranging from 0 to 1",
        ],
        forbidden_claims=["RGB 3-channel inputs"],
        relevant_segment_ids=[101, 102],
        required_video_ids=["vid-1"],
    )

    # 1. Complete, properly grounded answer (explicitly refutes forbidden claim with negation)
    good_pred = AnswerPrediction(
        example_id="Q1",
        answer_text=(
            "A 28x28 input image corresponds to 784 input neurons [E1]. "
            "Each pixel holds a grayscale value ranging from 0 to 1 [E2], "
            "and it does not use RGB 3-channel inputs."
        ),
        answer_status=AnswerStatus.ANSWERED,
        sufficiency_state=SufficiencyState.SUFFICIENT,
        predicted_citation_ids=["E1", "E2"],
        valid_evidence_ids=["E1", "E2", "E3"],
        resolved_evidence_segment_ids=[101, 102],
        cited_segments=[
            _make_cited_record("E1", 101),
            _make_cited_record("E2", 102),
        ],
        workspace_id="ws-1",
    )
    good_res = evaluator.evaluate_example(ex, good_pred, workspace_id="ws-1")
    assert isinstance(good_res, AnswerExampleEvaluation)
    assert good_res.completeness_label == "complete"
    assert good_res.lexical_fact_coverage == pytest.approx(1.0)
    assert good_res.forbidden_claims_detected == []
    assert good_res.abstention_outcome == AnswerAbstentionOutcome.ANSWERED_AS_EXPECTED
    assert good_res.lexical_answer_passed is True
    assert good_res.grounded_answer_passed is True
    assert good_res.citation_evaluation is not None
    assert good_res.citation_evaluation.citation_precision == pytest.approx(1.0)
    assert good_res.citation_evaluation.citation_recall == pytest.approx(1.0)

    # 2. Partial answer: matches only 1 of 2 facts
    partial_pred = AnswerPrediction(
        example_id="Q1",
        answer_text="The 28x28 input image corresponds to 784 input neurons [E1].",
        predicted_citation_ids=["E1"],
        valid_evidence_ids=["E1"],
        cited_segments=[_make_cited_record("E1", 101)],
        workspace_id="ws-1",
    )
    partial_res = evaluator.evaluate_example(ex, partial_pred, workspace_id="ws-1")
    assert partial_res.completeness_label == "partial"
    assert partial_res.lexical_fact_coverage == pytest.approx(0.5)
    assert partial_res.lexical_answer_passed is False
    assert partial_res.grounded_answer_passed is False

    # 3. Single shared keyword ("neurons") or wrong numeric fact ("1024 input neurons") must fail
    wrong_pred = AnswerPrediction(
        example_id="Q1",
        answer_text="The network has 1024 neurons for pixels [E1].",
        predicted_citation_ids=["E1"],
        valid_evidence_ids=["E1"],
        cited_segments=[_make_cited_record("E1", 101)],
    )
    wrong_res = evaluator.evaluate_example(ex, wrong_pred)
    assert wrong_res.completeness_label == "insufficient"
    assert wrong_res.lexical_fact_coverage == 0.0
    assert wrong_res.lexical_answer_passed is False


def test_forbidden_and_unsupported_claims_and_abstention_outcomes() -> None:
    evaluator = AnswerEvaluator()
    ex_abstain = _make_example(
        "Q-ABS",
        required_facts=["Adam does not appear in either transcript"],
        forbidden_claims=["beta1=0.9, beta2=0.999"],
        expected_abstention=True,
        relevant_segment_ids=[],
        min_citations=0,
        category=EvaluationCategory.ABSENT_INFORMATION,
    )
    ex_pos = _make_example(
        "Q-POS",
        required_facts=["Two hidden layers with 16 neurons"],
        forbidden_claims=["Three hidden layers of 32 neurons"],
        expected_abstention=False,
        relevant_segment_ids=[201],
        min_citations=1,
    )

    # 1. Correct abstention
    true_abs = evaluator.evaluate_example(
        ex_abstain,
        AnswerPrediction(
            example_id="Q-ABS",
            answer_text="I could not find sufficient evidence; Adam does not appear in either transcript.",
            answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            sufficiency_state=SufficiencyState.INSUFFICIENT,
        ),
    )
    assert true_abs.abstention_outcome == AnswerAbstentionOutcome.TRUE_ABSTENTION
    assert true_abs.abstention_correct is True
    assert true_abs.insufficient_evidence_handled_properly is True
    assert true_abs.completeness_label == "abstained"
    assert true_abs.grounded_answer_passed is True

    # 2. Missed abstention + forbidden claim + fabricated unsupported claims
    missed_abs = evaluator.evaluate_example(
        ex_abstain,
        AnswerPrediction(
            example_id="Q-ABS",
            answer_text="The speaker recommends beta1=0.9, beta2=0.999 for Adam [E1].",
            answer_status=AnswerStatus.ANSWERED,
            sufficiency_state=SufficiencyState.SUFFICIENT,
            predicted_citation_ids=["E1"],
            valid_evidence_ids=[],
            unsupported_claims=["Recommends Adam optimizer hyperparameters absent from video."],
        ),
    )
    assert missed_abs.abstention_outcome == AnswerAbstentionOutcome.MISSED_ABSTENTION
    assert missed_abs.abstention_correct is False
    assert missed_abs.forbidden_claims_detected == ["beta1=0.9, beta2=0.999"]
    assert missed_abs.forbidden_claim_rate == pytest.approx(1.0)
    assert missed_abs.unsupported_claim_count >= 2
    assert missed_abs.grounded_answer_passed is False

    # 3. False abstention on answerable question
    false_abs = evaluator.evaluate_example(
        ex_pos,
        AnswerPrediction(
            example_id="Q-POS",
            answer_text="I could not find sufficient evidence in the selected videos.",
            answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            sufficiency_state=SufficiencyState.INSUFFICIENT,
        ),
    )
    assert false_abs.abstention_outcome == AnswerAbstentionOutcome.FALSE_ABSTENTION
    assert false_abs.abstention_correct is False
    assert false_abs.grounded_answer_passed is False

    # 4. Generation failed stays explicit without masquerading as hallucination or pass
    gen_failed = evaluator.evaluate_example(
        ex_pos,
        AnswerPrediction(
            example_id="Q-POS",
            answer_text="",
            answer_status=AnswerStatus.GENERATION_FAILED,
        ),
    )
    assert gen_failed.abstention_outcome == AnswerAbstentionOutcome.GENERATION_FAILED
    assert gen_failed.completeness_label == "failed"
    assert gen_failed.lexical_answer_passed is False
    assert gen_failed.grounded_answer_passed is False


def test_citation_precision_recall_duplicates_invalid_missing_and_consistency() -> None:
    evaluator = AnswerEvaluator()

    # Exact prompt ID benchmark case: E1, E2 expected; predicted duplicates [e1, E1] + fabricated E99 (missing E2)
    ex_ids = _make_example(
        "Q-CIT-IDS",
        required_facts=["Bias is added to the weighted sum"],
        selected_video_ids=["vid-1", "vid-2"],
        relevant_segment_ids=[301, 302],
        min_citations=2,
        required_video_ids=["vid-1", "vid-2"],
        required_citation_ids=["E1", "E2"],
    )
    pred = AnswerPrediction(
        example_id="Q-CIT-IDS",
        answer_text="Bias is added to the weighted sum [E1][E99][E3].",
        predicted_citation_ids=["[e1]", "E1", "E99"],
        valid_evidence_ids=["E1", "E2", "E3"],
        cited_segments=[_make_cited_record("E1", 301, video_id="vid-1")],
        workspace_id="ws-1",
    )
    res = evaluator.evaluate_example(ex_ids, pred, workspace_id="ws-1")
    assert res.lexical_answer_passed is True  # Fact covered, independent of bad citations
    assert res.citation_evaluation is not None
    # Deduped predicted = ["E1", "E99"], duplicates = ["E1"], valid = ["E1"], missing = ["E2"]
    assert res.citation_evaluation.duplicate_citation_ids == ["E1"]
    assert res.citation_evaluation.invalid_citation_ids == ["E99"]
    assert res.citation_evaluation.missing_citation_ids == ["E2"]
    assert res.citation_evaluation.citation_precision == pytest.approx(0.5)
    assert res.citation_evaluation.citation_recall == pytest.approx(0.5)
    assert res.citation_evaluation.citation_validity == pytest.approx(0.5)
    # Inline [E3] in answer_text missing from predicted_citation_ids + [E99] invalid
    assert "E3" in res.dangling_inline_citation_ids
    assert "E99" in res.dangling_inline_citation_ids
    assert res.citation_consistency_passed is False
    assert res.min_citations_met is False
    assert res.missing_required_video_ids == ["vid-2"]
    assert res.cross_video_coverage_met is False
    assert res.citation_requirements_met is False
    assert res.grounded_answer_passed is False

    # Positive answer citing zero citations on non-abstained example flagged unsupported & missing citations
    no_cit_pred = AnswerPrediction(
        example_id="Q-CIT-IDS",
        answer_text="Bias is added to the weighted sum.",
        predicted_citation_ids=[],
        valid_evidence_ids=["E1", "E2"],
    )
    no_cit_res = evaluator.evaluate_example(ex_ids, no_cit_pred)
    assert no_cit_res.min_citations_met is False
    assert no_cit_res.unsupported_claim_count >= 1
    assert no_cit_res.grounded_answer_passed is False


def test_timestamp_range_verification_and_production_answer_response_adapter() -> None:
    evaluator = AnswerEvaluator()
    ex_ts = _make_example(
        "VG-TS",
        required_facts=["ReLU stands for rectified linear unit"],
        relevant_segment_ids=[1996],
        selected_video_ids=["vid-ch1"],
        min_citations=1,
        required_video_ids=["vid-ch1"],
        expected_timestamp_range_sec=(1055.76, 1067.4),
    )

    good_item = EvidenceItem(
        evidence_id="E1",
        segment_id=1996,
        video_id="vid-ch1",
        workspace_id="ws-1",
        youtube_id="aircAruvnKk",
        video_title="Chapter 1",
        channel="3Blue1Brown",
        cleaned_text="ReLU stands for rectified linear unit.",
        start_sec=1059.4,
        end_sec=1062.0,
        score=0.9,
        semantic_score=0.9,
        keyword_score=0.5,
        semantic_rank=1,
        keyword_rank=1,
        rrf_score=0.03,
        match_source="hybrid",
        inclusion_reason="hybrid match",
        timestamp_label="17:39",
        timestamp_url="https://www.youtube.com/watch?v=aircAruvnKk&t=1059",
    )
    good_citation = Citation(
        citation_id="E1",
        video_id="vid-ch1",
        video_title="Chapter 1",
        youtube_video_id="aircAruvnKk",
        segment_id=1996,
        start_sec=1059.4,
        end_sec=1062.0,
        cited_text="ReLU stands for rectified linear unit.",
        timestamp_url="https://www.youtube.com/watch?v=aircAruvnKk&t=1059",
        display_label="[Chapter 1 — 17:39]",
    )
    response = AnswerResponse(
        question=ex_ts.question,
        answer_text="ReLU stands for rectified linear unit [E1].",
        answer_status=AnswerStatus.ANSWERED,
        evidence_strength=EvidenceStrength.STRONG,
        sufficiency=SufficiencyAssessment(
            strength=EvidenceStrength.STRONG,
            qualifying_segment_count=1,
            total_retrieved_count=1,
            contributing_video_count=1,
            selected_video_count=1,
            top_semantic_score=0.9,
            top_keyword_score=0.5,
            top_rrf_score=0.03,
            is_sufficient=True,
            sufficiency_state=SufficiencyState.SUFFICIENT,
        ),
        citations=[good_citation],
        evidence_count=1,
        evidence_items=[good_item],
    )

    adapted_pred = answer_prediction_from_response(
        "VG-TS", response, workspace_id="ws-1", model_name="gemini-2.5-flash", latency_ms=25.0
    )
    ts_eval = evaluator.evaluate_example(ex_ts, adapted_pred, workspace_id="ws-1")
    assert ts_eval.timestamp_in_range is True
    assert ts_eval.grounded_answer_passed is True
    assert ts_eval.citation_evaluation is not None
    assert ts_eval.citation_evaluation.expected_citation_ids == ["seg:1996"]
    assert ts_eval.citation_evaluation.predicted_citation_ids == ["seg:1996"]

    # Out-of-window timestamp citation fails timestamp_in_range
    wrong_ts_pred = AnswerPrediction(
        example_id="VG-TS",
        answer_text="ReLU stands for rectified linear unit [E1].",
        predicted_citation_ids=["E1"],
        valid_evidence_ids=["E1"],
        cited_segments=[_make_cited_record("E1", 1996, video_id="vid-ch1", start_sec=10.0, end_sec=15.0)],
        workspace_id="ws-1",
    )
    bad_ts_eval = evaluator.evaluate_example(ex_ts, wrong_ts_pred, workspace_id="ws-1")
    assert bad_ts_eval.timestamp_in_range is False
    assert bad_ts_eval.citation_requirements_met is False
    assert bad_ts_eval.grounded_answer_passed is False


def test_pending_missing_malformed_and_scope_errors_handled_strictly() -> None:
    evaluator = AnswerEvaluator()
    ex1 = _make_example("Q1", relevant_segment_ids=[101])
    ex_pending = _make_example(
        "Q2",
        relevant_segment_ids=[],
        expected_abstention=True,
        annotation_status=AnnotationStatus.NEEDS_ANNOTATION,
    )
    ds = _make_dataset([ex1, ex_pending])

    # Pending excluded on evaluate_dataset, rejected on evaluate_example
    with pytest.raises(EvaluationError, match="needs_annotation"):
        evaluator.evaluate_example(
            ex_pending,
            AnswerPrediction(example_id="Q2", answer_text="", answer_status=AnswerStatus.INSUFFICIENT_EVIDENCE),
        )

    # Missing prediction raises by default, skips cleanly when policy="skip"
    with pytest.raises(EvaluationError, match="Missing answer prediction"):
        evaluator.evaluate_dataset(ds, [], missing_prediction_policy="raise")

    skip_report = evaluator.evaluate_dataset(ds, [], missing_prediction_policy="skip")
    assert skip_report.evaluated_count == 0
    assert skip_report.skipped_count == 2
    assert skip_report.skipped_by_reason == {"missing_prediction": 1, "pending_annotation": 1}
    assert {s.reason for s in skip_report.skipped_examples} == {
        AnswerSkipReason.MISSING_PREDICTION,
        AnswerSkipReason.PENDING_ANNOTATION,
    }

    # Malformed predictions / mismatched IDs / workspace & video scope breaches rejected
    with pytest.raises(EvaluationError, match="Mismatched AnswerPrediction example_id"):
        evaluator.evaluate_example(ex1, AnswerPrediction(example_id="OTHER", answer_text="Hi"))
    with pytest.raises(EvaluationError, match="Workspace isolation violation"):
        evaluator.evaluate_example(
            ex1,
            AnswerPrediction(example_id="Q1", answer_text="Hi", workspace_id="ws-evil"),
            workspace_id="ws-1",
        )
    with pytest.raises(EvaluationError, match="Video filter violation"):
        evaluator.evaluate_example(
            ex1,
            AnswerPrediction(
                example_id="Q1",
                answer_text="Hi [E1]",
                predicted_citation_ids=["E1"],
                valid_evidence_ids=["E1"],
                cited_segments=[_make_cited_record("E1", 101, video_id="vid-foreign")],
            ),
            workspace_id="ws-1",
        )
    with pytest.raises(ValueError, match="segment_id"):
        CitedEvidenceRecord(citation_id="E1", segment_id=True, video_id="vid-1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="latency_ms"):
        AnswerPrediction(example_id="Q1", answer_text="Hi", latency_ms=-1.0)
    with pytest.raises(EvaluationError, match="blank example_id key"):
        evaluator.evaluate_dataset(ds, {"  ": AnswerPrediction(example_id="Q1", answer_text="x")})
    with pytest.raises(EvaluationError, match="Unsupported prediction type"):
        evaluator.evaluate_dataset(ds, {"Q1": "bad"})  # type: ignore[dict-item]


def test_deterministic_repeated_execution_on_committed_gold_v1_dataset_and_opt_in_judge() -> None:
    gold_ds = load_dataset(_GOLD_DATASET_PATH)
    evaluator = AnswerEvaluator()

    # Deterministic empty/abstained synthetic fixtures for schema & pipeline verification (never claimed live)
    preds = [
        AnswerPrediction(
            example_id=ex.example_id,
            answer_text=(
                "I could not find sufficient evidence in the selected videos."
                if ex.expected_abstention
                else " ".join(ex.expected_answer_characteristics.required_facts)
            ),
            answer_status=(
                AnswerStatus.INSUFFICIENT_EVIDENCE
                if ex.expected_abstention
                else AnswerStatus.ANSWERED
            ),
            sufficiency_state=(
                SufficiencyState.INSUFFICIENT if ex.expected_abstention else SufficiencyState.SUFFICIENT
            ),
            predicted_citation_ids=[] if ex.expected_abstention else ["E1"],
            valid_evidence_ids=[] if ex.expected_abstention else ["E1"],
            resolved_evidence_segment_ids=[] if ex.expected_abstention else list(ex.relevant_segment_ids[:1]),
            cited_segments=(
                []
                if ex.expected_abstention
                else [
                    _make_cited_record(
                        "E1",
                        ex.relevant_segment_ids[0],
                        video_id=ex.selected_video_ids[0],
                        workspace_id=None,
                        start_sec=(
                            ex.expected_citation_requirements.expected_timestamp_range_sec[0]
                            if ex.expected_citation_requirements.expected_timestamp_range_sec
                            else 10.0
                        ),
                        end_sec=(
                            ex.expected_citation_requirements.expected_timestamp_range_sec[1]
                            if ex.expected_citation_requirements.expected_timestamp_range_sec
                            else 12.0
                        ),
                    )
                ]
            ),
        )
        for ex in gold_ds.examples
        if ex.annotation_status != AnnotationStatus.NEEDS_ANNOTATION
    ]

    report_1 = evaluator.evaluate_dataset(gold_ds, preds)
    report_2 = evaluator.evaluate_dataset(gold_ds, preds)
    assert report_1.model_dump() == report_2.model_dump()
    assert AnswerEvaluationReport.model_validate_json(report_1.model_dump_json()) == report_1
    assert report_1.is_offline_evaluation is True
    assert report_1.evaluated_count == 13
    assert report_1.skipped_count == 1  # VG-14 pending
    assert report_1.skipped_by_reason == {"pending_annotation": 1}

    # Optional opt-in LLM judge tested purely with injected mock client (zero live calls)
    class _FakeJudgeClient:
        model = "fake-judge-v1"

        def __init__(self, fail: bool = False) -> None:
            self.fail = fail
            self.calls = 0

        def generate_structured(self, prompt: str, **kwargs: Any) -> LLMJudgeScorePayload:
            self.calls += 1
            if self.fail:
                raise GenerationQuotaExhaustedError("Simulated quota failure AIzaFakeKey1234567890123456")
            return LLMJudgeScorePayload(
                evidence_faithfulness=0.95,
                answer_relevance=0.9,
                unsupported_claims=[],
                verdict="supported",
                rationale="Supported by excerpt E1.",
                supporting_evidence_ids=["E1"],
            )

    judge_client = _FakeJudgeClient()
    judge = OptionalLLMAnswerJudge(llm_client=judge_client)  # type: ignore[arg-type]
    judged = evaluator.evaluate_example(gold_ds.examples[0], preds[0], llm_judge=judge)
    assert judge_client.calls == 1
    assert judged.llm_judge is not None
    assert judged.llm_judge.judge_prompt_version == ANSWER_JUDGE_PROMPT_VERSION
    assert judged.llm_judge.is_objective_ground_truth is False
    assert judged.llm_judge.score is not None
    assert judged.llm_judge.score.verdict == "supported"

    # Judge failure degrades gracefully without crashing evaluation or exposing secrets
    failing_judge = OptionalLLMAnswerJudge(llm_client=_FakeJudgeClient(fail=True))  # type: ignore[arg-type]
    failed_judged = evaluator.evaluate_example(gold_ds.examples[0], preds[0], llm_judge=failing_judge)
    assert failed_judged.llm_judge is not None
    assert failed_judged.llm_judge.score is None
    assert failed_judged.llm_judge.error is not None
    assert "AIzaFakeKey" not in failed_judged.llm_judge.error


def test_answer_evaluator_contraction_negation_inversion_and_evidence_case_handling() -> None:
    from vidscope.answering.citation_validator import extract_inline_evidence_ids

    evaluator = AnswerEvaluator()

    # 1. Case-insensitive inline evidence extraction for [e1], E2
    assert extract_inline_evidence_ids("See [e1] and also e2.") == ["E1", "E2"]

    # 2. Contraction expansion: "doesn't" == "does not"
    ex_contract = _make_example(
        "CON-1",
        required_facts=["Gradient descent does not guarantee a global minimum"],
    )
    res_contract = evaluator.evaluate_example(
        ex_contract,
        AnswerPrediction(
            example_id="CON-1",
            answer_text="Gradient descent doesn't guarantee a global minimum in non-convex spaces [E1].",
            answer_status=AnswerStatus.ANSWERED,
            sufficiency_state=SufficiencyState.SUFFICIENT,
            predicted_citation_ids=["E1"],
            valid_evidence_ids=["E1"],
            resolved_evidence_segment_ids=[101],
            cited_segments=[_make_cited_record("E1", 101)],
        ),
    )
    assert res_contract.required_facts_matched == ["Gradient descent does not guarantee a global minimum"]
    assert res_contract.lexical_fact_coverage == pytest.approx(1.0)

    # 3. Negation inversion guard: negated sentence must NOT match affirmative fact
    ex_pos = _make_example(
        "NEG-GUARD",
        required_facts=["Gradient descent computes partial derivatives"],
    )
    res_neg = evaluator.evaluate_example(
        ex_pos,
        AnswerPrediction(
            example_id="NEG-GUARD",
            answer_text="Gradient descent never computes partial derivatives [E1].",
            answer_status=AnswerStatus.ANSWERED,
            sufficiency_state=SufficiencyState.SUFFICIENT,
            predicted_citation_ids=["E1"],
            valid_evidence_ids=["E1"],
            resolved_evidence_segment_ids=[101],
            cited_segments=[_make_cited_record("E1", 101)],
        ),
    )
    assert res_neg.required_facts_matched == []
    assert res_neg.lexical_fact_coverage == 0.0

    # 4. Timestamp ordering validation rejects end_sec < start_sec
    with pytest.raises(ValueError, match="end_sec"):
        CitedEvidenceRecord(
            evidence_id="E1",
            video_id="vid-1",
            segment_id=101,
            start_sec=30.0,
            end_sec=20.0,
        )
