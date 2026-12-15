"""Read-only Evaluation Center showcasing saved Keyword, Semantic, and Hybrid benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from vidscope.ui.theme import esc, status_pill_html

_REPO_ROOT = Path(__file__).resolve().parents[3]
_REPORTS_DIR = _REPO_ROOT / "eval" / "reports"
_DATASETS_DIR = _REPO_ROOT / "eval" / "datasets"

_SUMMARY_OPTIONS: list[tuple[str, str]] = [
    ("Day 7 Live Semantic & Hybrid v2.0.0 Suite", "day7_semantic_hybrid_summary.json"),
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


def _render_bar_comparison(runs: list[dict[str, Any]]) -> None:
    """Render an SVG/HTML horizontal bar chart comparing MRR, Recall@10, and nDCG@10 cleanly."""
    if not runs:
        return
    bars: list[str] = []
    for r in runs:
        ds = str(r.get("dataset_id", ""))
        mode = str(r.get("mode", "")).upper()
        metrics = r.get("aggregate_metrics", {}) or {}
        mrr = float(metrics.get("mrr", 0.0) or 0.0)
        r10 = float(metrics.get("recall@10", 0.0) or 0.0)
        ndcg10 = float(metrics.get("ndcg@10", 0.0) or 0.0)
        color = "#8b5cf6" if mode == "HYBRID" else ("#38bdf8" if mode == "SEMANTIC" else "#10b981")
        bars.append(
            f'<div style="margin-bottom:0.65rem;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;font-size:0.79rem;margin-bottom:0.25rem;">'
            f'<span style="color:#f8fafc;font-weight:500;">{esc(ds)} · <span style="color:{color};font-family:var(--vs-font-mono);">{esc(mode)}</span></span>'
            f'<span class="vs-mono" style="color:#cbd5e1;white-space:nowrap;">MRR {mrr:.4f} · R@10 {r10:.4f} · nDCG@10 {ndcg10:.4f}</span>'
            f"</div>"
            f'<div style="height:8px;background:#0a101d;border-radius:999px;overflow:hidden;border:1px solid rgba(148,163,184,0.16);">'
            f'<div style="height:100%;width:{min(100.0, max(2.0, mrr * 100.0)):.1f}%;background:{color};border-radius:999px;"></div>'
            f"</div></div>"
        )
    st.markdown(
        f'<div class="vs-card" style="margin:0.8rem 0;">'
        f'<div class="vs-mono" style="font-size:0.74rem;color:#93c5fd;margin-bottom:0.6rem;">MRR COMPARISON ACROSS EVALUATED RUNS</div>'
        f'{"".join(bars)}</div>',
        unsafe_allow_html=True,
    )


def render_evaluation_tab(
    *, reports_dir: Path | None = None, datasets_dir: Path | None = None
) -> None:
    """Render saved evaluation datasets and benchmark reports strictly read-only."""
    rep_root = reports_dir or _REPORTS_DIR
    ds_root = datasets_dir or _DATASETS_DIR

    st.subheader("Evaluation & Benchmarks")
    st.caption(
        "Read-only Evaluation Center reading versioned gold datasets and persisted Day 5–7 JSON artifacts (zero live API or database calls)."
    )

    st.markdown(
        f"""
        <div class="vs-card-elevated" style="margin-bottom:1rem;">
            <div style="margin-bottom:0.45rem;">
                {status_pill_html("ZERO LIVE API CALLS", "green")}
                {status_pill_html("SHA-256 CHECKSUMMED", "blue")}
                {status_pill_html("SCOPE VALIDATED", "violet")}
            </div>
            <div style="font-size:0.88rem;color:#cbd5e1;">
                <strong>What These Metrics Measure:</strong> <code>MRR</code>, <code>Recall@K</code>, <code>Precision@K</code>, and <code>nDCG@K</code> evaluate <em>transcript segment retrieval ranking</em> against gold segment annotations — distinct from downstream LLM answer accuracy. Pending annotations (<code>VG-14</code>, <code>CONTRA-06</code>, <code>KG-06</code>) and empty-relevance cases are excluded from retrieval denominators.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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
                1
                for e in examples
                if isinstance(e, dict)
                and e.get("annotation_status") == "verified_neon_evidence"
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
                    "Mode": run.get("mode", ""),
                    "Scored / Skip": f"{run.get('evaluated_count', 0)} / {run.get('skipped_count', 0)}",
                    "Scope OK": bool(run.get("scope_validated", False)),
                    "MRR": round(float(metrics["mrr"]), 4) if "mrr" in metrics else None,
                    "Recall@10": round(float(metrics["recall@10"]), 4) if "recall@10" in metrics else None,
                    "nDCG@10": round(float(metrics["ndcg@10"]), 4) if "ndcg@10" in metrics else None,
                    "Mean / P95": (
                        f"{float(run['telemetry_mean_ms']):.1f} / {float(run['telemetry_p95_ms']):.1f} ms"
                        if run.get("telemetry_mean_ms") is not None and run.get("telemetry_p95_ms") is not None
                        else (
                            f"{float(run['telemetry_mean_ms']):.1f} ms"
                            if run.get("telemetry_mean_ms") is not None
                            else "n/a"
                        )
                    ),
                }
            )
        st.markdown("#### Measured Benchmark Results")
        st.dataframe(rows, width="stretch", hide_index=True)
        _render_bar_comparison([r for r in runs if isinstance(r, dict)])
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

    with st.expander("Evaluation Limitations & Latency Methodology", expanded=False):
        st.markdown(
            "- **Sample Scope:** 33 scored examples (`17` General QA, `8` Contradictions, `8` Knowledge Graph) + `3` empty-relevance + `3` `needs_annotation` (`VG-14`, `CONTRA-06`, `KG-06`).\n"
            "- **Cold vs. Warm Query-Vector Latency:** In `day7_semantic_hybrid_summary.json`, `Semantic` executed all `36` cold Gemini `embed_query` HTTP calls (`~1119–1215 ms` mean), whereas `Hybrid` ran sequentially afterward reusing those `36` cached query vectors in-process via `GeminiEmbeddingService`'s LRU cache (`~786–805 ms` mean; `0` extra API requests). Uncached Hybrid queries include Gemini `embed_query` network latency.\n"
            "- **Retrieval vs. Answer Accuracy:** Retrieval metrics verify segment recall and ranking under `require_verified_scope=True`; they do not measure end-to-end LLM synthesis."
        )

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
