"""Deterministic tests for Phase 3E UnifiedEvaluationRunner, telemetry, reports, comparison, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from vidscope.answering.models import AnswerStatus, ContradictionLabel, SufficiencyState
from vidscope.evaluation.answer_evaluator import AnswerPrediction, CitedEvidenceRecord
from vidscope.evaluation.contradiction_evaluator import ContradictionPrediction
from vidscope.evaluation.dataset_loader import load_dataset
from vidscope.evaluation.kg_evaluator import (
    KGPredictedEntity,
    KGPredictedRelationship,
    KGPrediction,
)
from vidscope.evaluation.models import (
    AnnotationStatus,
    EvaluationCategory,
    EvaluationError,
    RetrievalMethod,
    RetrievalResult,
)
from vidscope.evaluation.reports import (
    EVALUATOR_VERSION,
    InputProvenanceType,
    UnifiedEvaluationReport,
    compare_evaluation_reports,
    load_json_report,
    render_markdown_report,
    save_json_report,
    save_markdown_report,
)
from vidscope.evaluation.runner import (
    EvaluationComponent,
    EvaluationPredictionBundle,
    UnifiedEvaluationRunner,
    main as cli_main,
)
from vidscope.evaluation.telemetry import (
    EvaluationTelemetryConfig,
    sanitize_telemetry_text,
)
from vidscope.knowledge.models import ConfidenceLabel
from vidscope.retrieval.models import SearchMode

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATASETS_DIR = _REPO_ROOT / "eval" / "datasets"
_GOLD_PATH = _DATASETS_DIR / "vidscope_gold_v1.json"
_CONTRA_PATH = _DATASETS_DIR / "vidscope_contradictions_v1.json"
_KG_PATH = _DATASETS_DIR / "vidscope_kg_gold_v1.json"


def _build_gold_fixtures(gold_path: Path) -> EvaluationPredictionBundle:
    ds = load_dataset(gold_path)
    ret_results = []
    ans_preds = []
    for ex in ds.examples:
        if ex.annotation_status == AnnotationStatus.NEEDS_ANNOTATION:
            continue
        if ex.relevant_segment_ids:
            ret_results.append(
                RetrievalResult(
                    example_id=ex.example_id,
                    retrieval_method=RetrievalMethod.HYBRID,
                    retrieved_segment_ids=list(ex.relevant_segment_ids),
                    latency_ms=14.0,
                )
            )
        ans_preds.append(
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
                resolved_evidence_segment_ids=list(ex.relevant_segment_ids[:1]),
                cited_segments=(
                    []
                    if ex.expected_abstention
                    else [
                        CitedEvidenceRecord(
                            citation_id="E1",
                            segment_id=ex.relevant_segment_ids[0],
                            video_id=ex.selected_video_ids[0],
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
                latency_ms=None,  # verify missing latencies are not fabricated!
            )
        )
    return EvaluationPredictionBundle(
        input_provenance=InputProvenanceType.SYNTHETIC_TEST_FIXTURE,
        retrieval_method=RetrievalMethod.HYBRID,
        retrieval_results=ret_results,
        answer_predictions=ans_preds,
    )


def test_unified_runner_combined_orchestration_determinism_and_exports(tmp_path: Path) -> None:
    runner = UnifiedEvaluationRunner()
    bundle = _build_gold_fixtures(_GOLD_PATH)

    rep_1 = runner.evaluate(
        _GOLD_PATH,
        bundle=bundle,
        k_values=(1, 3, 5),
        telemetry_config=EvaluationTelemetryConfig(enabled=True),
        run_id="run_a",
    )
    rep_2 = runner.evaluate(
        _GOLD_PATH,
        bundle=bundle,
        k_values=(1, 3, 5),
        telemetry_config=EvaluationTelemetryConfig(enabled=False),
        run_id="run_b",
    )

    assert rep_1.metadata.evaluator_version == EVALUATOR_VERSION
    assert rep_1.metadata.dataset_id == "vidscope_gold_v1"
    assert rep_1.metadata.dataset_version == "1.1.0"
    assert len(rep_1.metadata.dataset_checksum_sha256) == 64
    assert rep_1.results.components_executed == ["retrieval", "answer"]
    assert rep_1.results.evaluated_examples_count == 13
    assert rep_1.results.skipped_examples_count == 1
    assert rep_1.results.category_breakdown["single_video_factual"]["retrieval.mrr"] == pytest.approx(1.0)
    assert "easy" in rep_1.results.difficulty_breakdown
    assert rep_1.metadata.workspace_scope_provenance.scope_validated is False
    assert rep_1.metadata.workspace_scope_provenance.unverified_example_count == 12

    # Deterministic payload digest MUST be identical despite distinct run_id, timestamps, and telemetry
    assert rep_1.deterministic_digest() == rep_2.deterministic_digest()
    assert rep_1.results.model_dump() == rep_2.results.model_dump()

    # Telemetry distinguishes measured retrieval_latency from unavailable answer_generation_latency & opt-out
    assert rep_1.telemetry.enabled is True
    assert rep_1.telemetry.evaluation_latency_ms is not None
    assert rep_1.telemetry.retrieval_latency.available is True
    assert rep_1.telemetry.retrieval_latency.sample_count == 12
    assert rep_1.telemetry.answer_generation_latency.available is False
    assert rep_1.telemetry.answer_generation_latency.unavailable_count == 13
    assert rep_2.telemetry.enabled is False
    assert rep_2.telemetry.evaluation_latency_ms is None
    assert rep_2.telemetry.retrieval_latency.available is False

    # JSON and Markdown exports & reload roundtrip
    json_path = save_json_report(rep_1, tmp_path / "report.json")
    md_path = save_markdown_report(rep_1, tmp_path / "report.md")
    reloaded = load_json_report(json_path)
    assert reloaded == rep_1
    md_text = md_path.read_text(encoding="utf-8")
    assert "vidscope_gold_v1" in md_text
    assert rep_1.deterministic_digest() in md_text
    assert "Unverified scope warning" in render_markdown_report(rep_1)


def test_runner_integrates_contradiction_kg_subsets_and_partial_failures() -> None:
    runner = UnifiedEvaluationRunner()

    contra_ds = load_dataset(_CONTRA_PATH)
    contra_preds = [
        ContradictionPrediction(
            example_id=ex.example_id,
            predicted_label=ex.contradiction_spec.expected_label,  # type: ignore[union-attr]
            segment_ids_a=list(ex.contradiction_spec.segment_ids_a),  # type: ignore[union-attr]
            segment_ids_b=list(ex.contradiction_spec.segment_ids_b),  # type: ignore[union-attr]
            video_ids_a=list(ex.contradiction_spec.video_ids_a),  # type: ignore[union-attr]
            video_ids_b=list(ex.contradiction_spec.video_ids_b),  # type: ignore[union-attr]
        )
        for ex in contra_ds.examples
        if ex.annotation_status != AnnotationStatus.NEEDS_ANNOTATION and ex.contradiction_spec is not None
    ]
    c_report = runner.evaluate(
        _CONTRA_PATH,
        contradiction_predictions=contra_preds,
        components=[EvaluationComponent.CONTRADICTION],
        example_ids=["CONTRA-01", "CONTRA-02"],
    )
    assert c_report.results.selected_example_ids == ["CONTRA-01", "CONTRA-02"]
    assert c_report.results.contradiction_report is not None
    assert c_report.results.contradiction_report.evaluated_count == 2

    kg_ds = load_dataset(_KG_PATH)
    ex1 = kg_ds.examples[0]
    assert ex1.kg_spec is not None
    kg_preds = [
        KGPrediction(
            example_id="KG-01",
            entities=[
                KGPredictedEntity(
                    canonical_name=ent.canonical_name,
                    node_type=ent.node_type,
                    provenance_type=ent.provenance_type,
                    supporting_segment_ids=list(ent.supporting_segment_ids),
                )
                for ent in ex1.kg_spec.expected_entities
            ],
            relationships=[
                KGPredictedRelationship(
                    source_canonical_name="Neuron",
                    source_type=ex1.kg_spec.expected_entities[0].node_type,
                    relationship_type="holds",
                    target_canonical_name="Activation",
                    target_type=ex1.kg_spec.expected_entities[1].node_type,
                    confidence_label=ConfidenceLabel.LOW,
                    supporting_segment_ids=[1768],
                )
            ],
        )
    ]
    k_report = runner.evaluate(
        _KG_PATH,
        kg_predictions=kg_preds,
        components=[EvaluationComponent.KNOWLEDGE_GRAPH],
        categories=[EvaluationCategory.SINGLE_VIDEO_FACTUAL],
        missing_prediction_policy="skip",
    )
    assert k_report.results.kg_report is not None
    assert k_report.results.kg_report.evaluated_count == 1
    assert k_report.results.kg_report.skipped_by_reason["missing_prediction"] == 2  # KG-02 & KG-05

    # Genuinely unknown prediction ID outside dataset MUST still raise even during subset filtering
    with pytest.raises(EvaluationError, match="unknown example_id"):
        runner.evaluate(
            _KG_PATH,
            kg_predictions=[KGPrediction(example_id="KG-BOGUS")],
            components=[EvaluationComponent.KNOWLEDGE_GRAPH],
            example_ids=["KG-01"],
        )

    # Partial failure tolerance: missing retrieval fails while answer succeeds when continue_on_component_error=True
    partial_fail = runner.evaluate(
        _GOLD_PATH,
        answer_predictions=_build_gold_fixtures(_GOLD_PATH).answer_predictions,
        components=[EvaluationComponent.RETRIEVAL, EvaluationComponent.ANSWER],
        missing_prediction_policy="raise",
        continue_on_component_error=True,
        telemetry_config=EvaluationTelemetryConfig(enabled=True),
    )
    assert partial_fail.results.retrieval_report is None
    assert partial_fail.results.answer_report is not None
    assert partial_fail.telemetry.failure_counts == {"retrieval": 1}
    assert any("retrieval" in err for err in partial_fail.results.errors)


def test_run_comparison_and_incompatible_comparisons() -> None:
    runner = UnifiedEvaluationRunner()
    good_bundle = _build_gold_fixtures(_GOLD_PATH)
    baseline = runner.evaluate(_GOLD_PATH, bundle=good_bundle, k_values=(1, 3))

    # Build regressed bundle (worse ranking + missing fact answer)
    regressed_bundle = good_bundle.model_copy(deep=True)
    regressed_bundle.retrieval_results[0] = RetrievalResult(
        example_id="VG-01",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[9999, 9998],
    )
    regressed_bundle.answer_predictions[0] = AnswerPrediction(
        example_id="VG-01",
        answer_text="RGB 3-channel inputs",
        predicted_citation_ids=["E1"],
        valid_evidence_ids=["E1"],
    )
    candidate = runner.evaluate(_GOLD_PATH, bundle=regressed_bundle, k_values=(1, 3))

    comp = compare_evaluation_reports(baseline, candidate)
    assert comp.identical_deterministic_results is False
    assert comp.regression_count > 0
    assert any(
        d.metric_key == "answer.forbidden_claim_rate" and d.status == "regressed"
        for d in comp.deltas
    )

    # Incompatible k_values rejected
    cand_diff_k = runner.evaluate(_GOLD_PATH, bundle=good_bundle, k_values=(1, 5))
    with pytest.raises(EvaluationError, match="k_values differ"):
        compare_evaluation_reports(baseline, cand_diff_k)

    # Incompatible subset rejected unless allow_subset_change=True
    cand_subset = runner.evaluate(_GOLD_PATH, bundle=good_bundle, example_ids=["VG-01"], k_values=(1, 3))
    with pytest.raises(EvaluationError, match="selected_example_ids differ"):
        compare_evaluation_reports(baseline, cand_subset)
    comp_subset = compare_evaluation_reports(baseline, cand_subset, allow_subset_change=True)
    assert len(comp_subset.deltas) > 0

    # Incompatible dataset rejected
    other_contra = runner.evaluate(
        _CONTRA_PATH, components=[EvaluationComponent.CONTRADICTION], missing_prediction_policy="skip"
    )
    with pytest.raises(EvaluationError, match="dataset_id mismatch"):
        compare_evaluation_reports(baseline, other_contra)


def test_cli_execution_exit_codes_secret_safety_and_missing_policies(tmp_path: Path) -> None:
    bundle = _build_gold_fixtures(_GOLD_PATH)
    bundle_path = tmp_path / "preds.json"
    bundle_path.write_text(json.dumps(bundle.model_dump(mode="json")), encoding="utf-8")

    out_json = tmp_path / "out" / "baseline.json"
    out_md = tmp_path / "out" / "baseline.md"

    # Success path via CLI
    code_ok = cli_main(
        [
            "--dataset",
            str(_GOLD_PATH),
            "--mode",
            "offline",
            "--predictions",
            str(bundle_path),
            "--k-values",
            "1,3",
            "--telemetry",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert code_ok == 0
    assert out_json.is_file()
    assert out_md.is_file()

    # Compare regressed run with --fail-on-regression -> exit code 1
    regressed = bundle.model_copy(deep=True)
    regressed.retrieval_results[0] = RetrievalResult(
        example_id="VG-01",
        retrieval_method=RetrievalMethod.HYBRID,
        retrieved_segment_ids=[999999],
    )
    reg_bundle_path = tmp_path / "reg_preds.json"
    reg_bundle_path.write_text(json.dumps(regressed.model_dump(mode="json")), encoding="utf-8")
    code_reg = cli_main(
        [
            "--dataset",
            str(_GOLD_PATH),
            "--predictions",
            str(reg_bundle_path),
            "--k-values",
            "1,3",
            "--compare-to",
            str(out_json),
            "--fail-on-regression",
        ]
    )
    assert code_reg == 1

    # Missing predictions with default policy="raise" -> exit code 2 (never fabricates predictions)
    assert cli_main(["--dataset", str(_GOLD_PATH), "--mode", "offline"]) == 2
    # Explicit --missing-policy skip -> exit code 0 cleanly
    assert cli_main(["--dataset", str(_GOLD_PATH), "--mode", "offline", "--missing-policy", "skip"]) == 0
    # Live mode without --opt-in-live -> exit code 2
    assert cli_main(["--dataset", str(_GOLD_PATH), "--mode", "live"]) == 2
    # Missing dataset path -> exit code 2
    assert cli_main(["--dataset", str(tmp_path / "missing.json")]) == 2

    # CLI --help works cleanly via subprocess on Windows
    help_proc = subprocess.run(
        [sys.executable, "-m", "vidscope.evaluation.runner", "--help"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--dataset" in help_proc.stdout
    assert "--missing-policy" in help_proc.stdout

    # Secret sanitization guard
    redacted = sanitize_telemetry_text(
        "Failed with key AIzaSyDummySecretValue1234567890 and postgresql://user:supersecret@db.neon.tech/vidscope"
    )
    assert "AIzaSyDummySecretValue" not in redacted
    assert "supersecret" not in redacted


def test_runner_retrieval_method_normalization_when_retrieval_omitted() -> None:
    runner = UnifiedEvaluationRunner()
    answer_preds = _build_gold_fixtures(_GOLD_PATH).answer_predictions

    # 1. SearchMode.HYBRID passed directly with retrieval component omitted
    hybrid_rep = runner.evaluate(
        _GOLD_PATH,
        answer_predictions=answer_preds,
        components=[EvaluationComponent.ANSWER],
        retrieval_method=SearchMode.HYBRID,
    )
    assert hybrid_rep.metadata.retrieval_method == RetrievalMethod.HYBRID
    assert hybrid_rep.results.retrieval_report is None
    assert hybrid_rep.results.answer_report is not None

    # 2. SearchMode.KEYWORD passed directly in the same situation
    kw_rep = runner.evaluate(
        _GOLD_PATH,
        answer_predictions=answer_preds,
        components=[EvaluationComponent.ANSWER],
        retrieval_method=SearchMode.KEYWORD,
    )
    assert kw_rep.metadata.retrieval_method == RetrievalMethod.KEYWORD
    assert kw_rep.results.retrieval_report is None

    # 3. String and RetrievalMethod inputs remain compatible
    str_rep = runner.evaluate(
        _GOLD_PATH,
        answer_predictions=answer_preds,
        components=[EvaluationComponent.ANSWER],
        retrieval_method=" semantic ",
    )
    assert str_rep.metadata.retrieval_method == RetrievalMethod.SEMANTIC

    enum_rep = runner.evaluate(
        _GOLD_PATH,
        answer_predictions=answer_preds,
        components=[EvaluationComponent.ANSWER],
        retrieval_method=RetrievalMethod.HYBRID,
    )
    assert enum_rep.metadata.retrieval_method == RetrievalMethod.HYBRID

    # 4. Invalid retrieval_method values raise a clear EvaluationError
    for bad_method in ("dense", "", "   "):
        with pytest.raises(EvaluationError, match="Unsupported retrieval_method"):
            runner.evaluate(
                _GOLD_PATH,
                answer_predictions=answer_preds,
                components=[EvaluationComponent.ANSWER],
                retrieval_method=bad_method,
            )

    with pytest.raises(EvaluationError, match="RetrievalMethod, SearchMode, or string"):
        runner.evaluate(
            _GOLD_PATH,
            answer_predictions=answer_preds,
            components=[EvaluationComponent.ANSWER],
            retrieval_method=123,  # type: ignore[arg-type]
        )


def test_runner_extracts_scoped_evidence_bundle_timing_breakdown_telemetry() -> None:
    from vidscope.answering.evidence_retriever import RetrievalTimingBreakdown, ScopedEvidenceBundle
    from vidscope.answering.models import EvidenceItem
    from vidscope.db.repository import VideoSummary

    ds = load_dataset(_GOLD_PATH)
    ex1 = ds.examples[0]
    vid_id = ex1.selected_video_ids[0]
    seg_id = ex1.relevant_segment_ids[0]
    summary = VideoSummary(
        id=vid_id,
        workspace_id="ws-live",
        source_key=f"yt:{vid_id[:6]}",
        youtube_id="aircAruvnKk",
        source_type="youtube",
        canonical_url="https://www.youtube.com/watch?v=aircAruvnKk",
        title="Test Video",
        channel="3Blue1Brown",
        duration_sec=1140,
        language="en",
        transcript_type="manual_captions",
        has_timestamps=True,
        status="ready",
        segment_count=286,
        created_at_iso="2026-12-01T00:00:00Z",
    )
    bundle = ScopedEvidenceBundle(
        workspace_id="ws-live",
        selected_videos=[summary],
        video_labels={vid_id: "Test Video"},
        evidence_items=[
            EvidenceItem(
                evidence_id="E1",
                segment_id=seg_id,
                video_id=vid_id,
                workspace_id="ws-live",
                youtube_id="aircAruvnKk",
                video_title="Test Video",
                channel="3Blue1Brown",
                cleaned_text="Test excerpt.",
                start_sec=10.0,
                end_sec=15.0,
                score=0.9,
                semantic_score=None,
                keyword_score=0.9,
                semantic_rank=None,
                keyword_rank=1,
                rrf_score=None,
                match_source="keyword",
                inclusion_reason="keyword #1",
                timestamp_label="00:10",
                timestamp_url="https://www.youtube.com/watch?v=aircAruvnKk&t=10s",
            )
        ],
        contributing_video_ids=[vid_id],
        non_contributing_video_ids=[],
        timing_breakdown=RetrievalTimingBreakdown(
            video_lookup_ms=20.0,
            search_ms=110.5,
            post_process_ms=12.0,
            total_ms=142.5,
            batched_multi_video=True,
        ),
    )

    runner = UnifiedEvaluationRunner()
    report = runner.evaluate(
        ds,
        example_ids=[ex1.example_id],
        retrieval_results={ex1.example_id: bundle},
        components=[EvaluationComponent.RETRIEVAL],
        retrieval_method=SearchMode.KEYWORD,
        workspace_id="ws-live",
        require_verified_scope=True,
        input_provenance=InputProvenanceType.ACTUAL_APPLICATION_OUTPUT,
        telemetry_config=EvaluationTelemetryConfig(enabled=True),
    )
    assert report.telemetry.retrieval_latency.available is True
    assert report.telemetry.retrieval_latency.sample_count == 1
    assert report.telemetry.retrieval_latency.mean_ms == pytest.approx(142.5)
    assert report.metadata.workspace_scope_provenance.scope_validated is True
    assert report.metadata.workspace_scope_provenance.verified_workspace_id == "ws-live"
