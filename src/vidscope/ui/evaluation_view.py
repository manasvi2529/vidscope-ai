"""Read-only Streamlit Evaluation & Benchmark Dashboard backed by versioned JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[3]
_REPORTS_DIR = _REPO_ROOT / "eval" / "reports"
_DATASETS_DIR = _REPO_ROOT / "eval" / "datasets"

_SUMMARY_OPTIONS: list[tuple[str, str]] = [
    ("Day 7 Live Keyword Suite (v1.1.0 + v2.0.0)", "day7_keyword_summary.json"),
    ("Day 6 Live Keyword Suite (v1.1.0)", "day6_keyword_summary_v1_1_0.json"),
]


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def render_evaluation_tab(*, reports_dir: Path | None = None, datasets_dir: Path | None = None) -> None:
    """Render saved evaluation datasets and benchmark reports strictly read-only."""
    rep_root = reports_dir or _REPORTS_DIR
    ds_root = datasets_dir or _DATASETS_DIR

    st.subheader("Evaluation & Benchmarks")
    st.caption(
        "Read-only view of versioned gold evaluation datasets and measured retrieval/evaluation reports "
        "(zero live API or database calls)."
    )

    dataset_files = sorted(ds_root.glob("*.json")) if ds_root.is_dir() else []
    if dataset_files:
        ds_rows: list[dict[str, Any]] = []
        for path in dataset_files:
            payload = _load_json_safe(path)
            if payload is None:
                continue
            examples = payload.get("examples", [])
            verified = sum(
                1 for e in examples if isinstance(e, dict) and e.get("annotation_status") == "verified_neon_evidence"
            )
            ds_rows.append(
                {
                    "Dataset": path.name,
                    "Version": payload.get("version", "unknown"),
                    "Total Examples": len(examples),
                    "Verified": verified,
                    "Pending": len(examples) - verified,
                }
            )
        if ds_rows:
            st.markdown("#### Versioned Gold Datasets")
            st.dataframe(ds_rows, width="stretch", hide_index=True)

    available_summaries = [
        (label, rep_root / fname)
        for label, fname in _SUMMARY_OPTIONS
        if (rep_root / fname).is_file()
    ]
    if not available_summaries:
        st.info(
            "No saved Day 6/Day 7 benchmark summaries found under `eval/reports/`. "
            "Run `python -m vidscope.evaluation.runner --help` to generate reports."
        )
        return

    selected_label = st.selectbox(
        "Benchmark Summary",
        options=[lbl for lbl, _ in available_summaries],
        key="eval_summary_select",
    )
    selected_path = dict(available_summaries)[selected_label]
    summary_payload = _load_json_safe(selected_path)
    if summary_payload is None:
        st.warning(f"Could not parse benchmark summary at `{selected_path.name}`.")
        return

    runs = summary_payload.get("runs")
    if isinstance(runs, list) and runs:
        rows: list[dict[str, Any]] = []
        for run in runs:
            if not isinstance(run, dict):
                continue
            metrics = run.get("aggregate_metrics", {}) or {}
            rows.append(
                {
                    "Dataset": run.get("dataset_id", ""),
                    "Version": run.get("dataset_version", ""),
                    "Mode": run.get("mode", ""),
                    "Status": run.get("status", ""),
                    "Evaluated": run.get("evaluated_count", 0),
                    "Scope Validated": bool(run.get("scope_validated", False)),
                    "MRR": round(float(metrics["mrr"]), 4) if "mrr" in metrics else None,
                    "Recall@10": round(float(metrics["recall@10"]), 4) if "recall@10" in metrics else None,
                    "nDCG@10": round(float(metrics["ndcg@10"]), 4) if "ndcg@10" in metrics else None,
                    "Mean Latency (ms)": (
                        round(float(run["telemetry_mean_ms"]), 1)
                        if run.get("telemetry_mean_ms") is not None
                        else None
                    ),
                }
            )
        st.markdown("#### Measured Benchmark Results")
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        datasets_map = summary_payload.get("datasets", {})
        if isinstance(datasets_map, dict) and datasets_map:
            rows = []
            for ds_name, info in datasets_map.items():
                if not isinstance(info, dict):
                    continue
                metrics = info.get("day6_metrics", {}) or {}
                rows.append(
                    {
                        "Dataset": ds_name,
                        "Evaluated": info.get("evaluated_count", 0),
                        "MRR": round(float(metrics["mrr"]), 4) if "mrr" in metrics else None,
                        "Recall@10": round(float(metrics["recall@10"]), 4) if "recall@10" in metrics else None,
                        "nDCG@10": round(float(metrics["ndcg@10"]), 4) if "ndcg@10" in metrics else None,
                        "Baseline Regressions": (info.get("comparison_vs_day5", {}) or {}).get("regressed_count"),
                    }
                )
            st.markdown("#### Measured Day 6 Improvement Summary")
            st.dataframe(rows, width="stretch", hide_index=True)

    report_files = sorted(rep_root.glob("*.json")) if rep_root.is_dir() else []
    if report_files:
        chosen_report = st.selectbox(
            "Inspect Individual Evaluation JSON Artifact",
            options=[p.name for p in report_files],
            key="eval_report_file_select",
        )
        rep_data = _load_json_safe(rep_root / chosen_report)
        if rep_data is not None:
            md_candidate = (rep_root / chosen_report).with_suffix(".md")
            if md_candidate.is_file():
                with st.expander(f"Markdown Summary ({md_candidate.name})", expanded=False):
                    st.markdown(md_candidate.read_text(encoding="utf-8"))
            with st.expander(f"Raw Metadata & Metrics ({chosen_report})", expanded=False):
                st.json(rep_data.get("metadata", rep_data))
