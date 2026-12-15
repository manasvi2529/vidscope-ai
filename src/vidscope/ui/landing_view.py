"""Public SaaS landing website view for VIDSCOPE AI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from vidscope.ui.theme import (
    GITHUB_ARCH_URL,
    GITHUB_README_URL,
    GITHUB_REPO_URL,
    brand_logo_svg,
    esc,
    evidence_flow_strip_svg,
    evidence_network_hero_svg,
    load_saved_benchmark_summaries,
    status_pill_html,
)


def _metric_lookup(
    runs: list[dict[str, Any]], dataset_id: str, mode: str
) -> dict[str, Any] | None:
    for item in runs:
        if item.get("dataset_id") == dataset_id and item.get("mode") == mode:
            return item
    return None


def _render_topnav(on_launch: Callable[[str], None]) -> None:
    nav_left, nav_mid, nav_right = st.columns([2.2, 4.6, 1.8], vertical_alignment="center")
    with nav_left:
        st.markdown(brand_logo_svg(), unsafe_allow_html=True)
    with nav_mid:
        st.markdown(
            f"""
            <nav class="vs-nav-links" aria-label="Primary landing navigation" style="justify-content:center;">
                <a href="#product">Product</a>
                <a href="#capabilities">Capabilities</a>
                <a href="#how-it-works">How It Works</a>
                <a href="#research">Research</a>
                <a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub</a>
            </nav>
            """,
            unsafe_allow_html=True,
        )
    with nav_right:
        if st.button(
            "Launch Workspace",
            type="primary",
            key="landing_nav_launch",
            use_container_width=True,
        ):
            on_launch("home")


def _render_hero(on_launch: Callable[[str], None]) -> None:
    col_copy, col_visual = st.columns([1.08, 1.0], gap="large", vertical_alignment="center")
    with col_copy:
        st.markdown(
            '<div class="vs-eyebrow">EVIDENCE INTELLIGENCE PLATFORM · MULTI-VIDEO RESEARCH</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <h1 class="vs-hero-title">
                Every video has a story.<br/>
                <span class="vs-accent">Every claim has evidence.</span>
            </h1>
            <p class="vs-hero-sub">
                Investigate multiple videos, discover connected claims, and trace every finding back to its original source.
                VIDSCOPE AI turns long-form technical video corpora into timestamp-verified research briefs, conflict reviews,
                and workspace-isolated knowledge graphs.
            </p>
            """,
            unsafe_allow_html=True,
        )
        cta_primary, cta_secondary = st.columns(2)
        with cta_primary:
            if st.button(
                "Start Investigating",
                type="primary",
                key="landing_hero_start",
                use_container_width=True,
            ):
                on_launch("explorer")
        with cta_secondary:
            if st.button(
                "Explore the Platform",
                key="landing_hero_explore",
                use_container_width=True,
            ):
                on_launch("home")

        st.markdown(
            """
            <div style="display:flex;flex-wrap:wrap;gap:0.55rem;margin-top:1.15rem;">
                <span class="vs-pill vs-pill-blue">Neon PostgreSQL 18 + pgvector</span>
                <span class="vs-pill vs-pill-violet">Hybrid RRF Retrieval</span>
                <span class="vs-pill vs-pill-green">DB-Verified Citations</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_visual:
        st.markdown(evidence_network_hero_svg(), unsafe_allow_html=True)


def _render_product_preview(on_launch: Callable[[str], None]) -> None:
    st.markdown('<div id="product"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="vs-section-head">
            <div class="vs-section-kicker">Product Preview · Evidence Trail</div>
            <h2 class="vs-section-title">From scattered lecture minutes to auditable claim lineage</h2>
            <p class="vs-section-desc">
                Interactive walkthrough using clearly labeled illustrative sample data modeled on multi-video neural network lectures.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    preview_mode = st.radio(
        "Preview Scenario",
        options=[
            "Investigation & Evidence Trail",
            "Cross-Video Comparison",
            "Insufficient-Evidence Abstention",
        ],
        horizontal=True,
        key="landing_preview_mode",
        label_visibility="collapsed",
    )

    if preview_mode == "Investigation & Evidence Trail":
        left, right = st.columns([1.05, 1.1], gap="large")
        with left:
            st.markdown(
                f"""
                <div class="vs-card-elevated">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.85rem;">
                        <span class="vs-mono" style="font-size:0.74rem;color:#93c5fd;">ILLUSTRATIVE SAMPLE OUTPUT</span>
                        {status_pill_html("Sufficient Evidence", "green")}
                    </div>
                    <div style="font-size:0.8rem;color:#94a3b8;margin-bottom:0.35rem;">RESEARCH QUESTION</div>
                    <div style="font-size:1.05rem;font-weight:600;color:#f8fafc;margin-bottom:1rem;">
                        How do weights and negative gradient steps interact during neural network training?
                    </div>
                    <div style="font-size:0.8rem;color:#94a3b8;margin-bottom:0.35rem;">GROUNDED FINDING</div>
                    <p style="font-size:0.93rem;color:#cbd5e1;margin-bottom:0.95rem;">
                        Weights parameterize how activations flow between layers <strong>[E1]</strong>, while gradient descent computes
                        the negative gradient vector of the cost function to nudge those weights toward lower loss <strong>[E2]</strong>.
                    </p>
                    <div style="display:flex;flex-wrap:wrap;gap:0.45rem;">
                        {status_pill_html("2/2 Selected Videos Contributed", "blue")}
                        {status_pill_html("0 Conflicting Segments", "slate")}
                        {status_pill_html("2 DB-Verified Citations", "violet")}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right:
            st.markdown(
                f"""
                <div class="vs-trail-node">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span class="vs-mono" style="font-size:0.75rem;color:#38bdf8;">E1 · Supporting Source</span>
                        <span class="vs-mono" style="font-size:0.75rem;color:#94a3b8;">[05:42 - 05:51]</span>
                    </div>
                    <div style="font-weight:600;color:#f8fafc;margin:0.25rem 0;">But what is a neural network? · 3Blue1Brown</div>
                    <div style="font-size:0.87rem;color:#cbd5e1;">"Each connection carries a weight that scales the previous layer's activation before bias summation."</div>
                </div>
                <div class="vs-trail-node is-emerald">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span class="vs-mono" style="font-size:0.75rem;color:#6ee7b7;">E2 · Supporting Source</span>
                        <span class="vs-mono" style="font-size:0.75rem;color:#94a3b8;">[08:17 - 08:28]</span>
                    </div>
                    <div style="font-weight:600;color:#f8fafc;margin:0.25rem 0;">Gradient descent, how neural networks learn · 3Blue1Brown</div>
                    <div style="font-size:0.87rem;color:#cbd5e1;">"Stepping proportional to the negative gradient of the cost function decreases prediction error iteratively."</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    elif preview_mode == "Cross-Video Comparison":
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(
                f"""
                <div class="vs-card">
                    <div style="margin-bottom:0.6rem;">{status_pill_html("ILLUSTRATIVE SAMPLE · SOURCE A", "blue")}</div>
                    <h4 style="margin:0 0 0.45rem 0;">Visual Geometric Perspective (3Blue1Brown)</h4>
                    <p style="font-size:0.9rem;color:#cbd5e1;">
                        Emphasizes gradient descent as descending a high-dimensional cost valley along steepest descent directions <strong>[E1 · 07:12]</strong>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="vs-card-violet">
                    <div style="margin-bottom:0.6rem;">{status_pill_html("ILLUSTRATIVE SAMPLE · DIFFERENT CONTEXT", "amber")}</div>
                    <h4 style="margin:0 0 0.45rem 0;">Algebraic Derivative Step (StatQuest)</h4>
                    <p style="font-size:0.9rem;color:#cbd5e1;">
                        Derives scalar chain-rule step sizes around residuals and learning-rate scaling <strong>[E2 · 04:48]</strong>.
                        Flagged as complementary context — never mislabeled as a contradiction.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f"""
            <div class="vs-card-elevated">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.7rem;">
                    <span class="vs-mono" style="font-size:0.74rem;color:#fcd34d;">ILLUSTRATIVE SAMPLE · ABSTENTION GUARDRAIL</span>
                    {status_pill_html("Insufficient Evidence", "amber")}
                </div>
                <div style="font-weight:600;color:#f8fafc;margin-bottom:0.45rem;">
                    "What Adam optimizer beta hyperparameters and PyTorch scheduler settings are recommended?"
                </div>
                <p style="font-size:0.92rem;color:#cbd5e1;margin-bottom:0.65rem;">
                    <code>I could not find sufficient evidence in the selected videos.</code>
                    VIDSCOPE AI gates generation behind deterministic quorum &amp; cosine sufficiency thresholds so unsupported questions abstain transparently instead of fabricating citations.
                </p>
                {status_pill_html("0/5 Videos Contributed Qualifying Evidence", "rose")}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_capabilities() -> None:
    st.markdown('<div id="capabilities"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="vs-section-head">
            <div class="vs-section-kicker">Core Capabilities</div>
            <h2 class="vs-section-title">Designed for rigorous multi-source verification</h2>
            <p class="vs-section-desc">
                Built on modular Python pipelines and PostgreSQL relational guarantees rather than fragile chat prompts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row 1: Asymmetric split (Signature Feature + Retrieval Stack)
    r1_a, r1_b = st.columns([1.25, 1.0], gap="large")
    with r1_a:
        st.markdown(
            f"""
            <div class="vs-card-elevated" style="height:100%;">
                <div style="margin-bottom:0.75rem;">{status_pill_html("01 · MULTI-VIDEO INTELLIGENCE", "blue")}</div>
                <h3 style="margin:0 0 0.55rem 0;font-size:1.3rem;">Investigate multiple lectures inside isolated workspaces</h3>
                <p style="font-size:0.93rem;color:#cbd5e1;">
                    Ingest standard YouTube links, Shorts, live URLs, or upload <code>.srt</code>, <code>.vtt</code>, <code>.txt</code>, and <code>.json</code> transcripts.
                    Every video is partitioned by workspace UUID, deduplicated via SHA-256 content hashes, and indexed with frame-accurate timestamps.
                </p>
                <div style="margin-top:0.95rem;">{evidence_flow_strip_svg()}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r1_b:
        st.markdown(
            f"""
            <div class="vs-card" style="height:100%;">
                <div style="margin-bottom:0.75rem;">{status_pill_html("02 · HYBRID RETRIEVAL", "violet")}</div>
                <h3 style="margin:0 0 0.55rem 0;font-size:1.22rem;">Semantic + Keyword + RRF</h3>
                <p style="font-size:0.92rem;color:#cbd5e1;">
                    Combines 1536d L2-normalized <code>gemini-embedding-001</code> pgvector HNSW search with PostgreSQL 18 GIN full-text quorum/IDF ranking, fused via Reciprocal Rank Fusion (<code>k=60</code>) and SQL <code>ROW_NUMBER()</code> multi-video batching.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Row 2: Varied 3-column bento (Grounded Q&A + Contradictions + Knowledge Graph)
    r2_a, r2_b, r2_c = st.columns([1.0, 1.05, 0.95], gap="large")
    with r2_a:
        st.markdown(
            f"""
            <div class="vs-card" style="height:100%;">
                <div style="margin-bottom:0.6rem;">{status_pill_html("03 · EVIDENCE-GROUNDED Q&A", "green")}</div>
                <h4 style="margin:0 0 0.45rem 0;">Verified citations &amp; honest abstention</h4>
                <p style="font-size:0.89rem;color:#cbd5e1;">
                    <code>CitationValidator</code> strips unverified handles and resolves <code>E1..En</code> strictly to database segment IDs, while <code>SufficiencyEvaluator</code> abstains when evidence falls short.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2_b:
        st.markdown(
            f"""
            <div class="vs-card-violet" style="height:100%;">
                <div style="margin-bottom:0.6rem;">{status_pill_html("04 · CLAIM & CONTRADICTION LAB", "amber")}</div>
                <h4 style="margin:0 0 0.45rem 0;">Separate disagreement from explanation differences</h4>
                <p style="font-size:0.89rem;color:#cbd5e1;">
                    Classifies cross-video claim pairs across 5 cautious labels and surfaces human-review status without falsely claiming factual proof from text variance alone.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r2_c:
        st.markdown(
            f"""
            <div class="vs-card" style="height:100%;">
                <div style="margin-bottom:0.6rem;">{status_pill_html("05 · KNOWLEDGE GRAPH", "blue")}</div>
                <h4 style="margin:0 0 0.45rem 0;">Provenance-locked concept map</h4>
                <p style="font-size:0.89rem;color:#cbd5e1;">
                    Extracts canonical entities, processes, and relationships bound by composite <code>(id, workspace_id)</code> PostgreSQL foreign keys.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Row 3: 2-column horizontal split (Research Studio + Evaluation Analytics)
    r3_a, r3_b = st.columns([1.0, 1.0], gap="large")
    with r3_a:
        st.markdown(
            f"""
            <div class="vs-card" style="height:100%;">
                <div style="margin-bottom:0.6rem;">{status_pill_html("06 · RESEARCH STUDIO", "blue")}</div>
                <h4 style="margin:0 0 0.45rem 0;">Structured research briefs &amp; exports</h4>
                <p style="font-size:0.89rem;color:#cbd5e1;">
                    Synthesizes single-video or comparative multi-video briefs with executive summaries, bibliographies, limitations, unresolved questions, and Markdown / XSS-escaped HTML downloads.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with r3_b:
        st.markdown(
            f"""
            <div class="vs-card" style="height:100%;">
                <div style="margin-bottom:0.6rem;">{status_pill_html("07 · EVALUATION & RETRIEVAL ANALYTICS", "green")}</div>
                <h4 style="margin:0 0 0.45rem 0;">Versioned gold benchmarks &amp; scope safety</h4>
                <p style="font-size:0.89rem;color:#cbd5e1;">
                    Measures MRR, Recall@K, Precision@K, nDCG@K, and stage latencies against checksummed <code>v1.1.0</code> and <code>v2.0.0</code> datasets under strict workspace ownership checks.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_how_it_works() -> None:
    st.markdown('<div id="how-it-works"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="vs-section-head">
            <div class="vs-section-kicker">Workflow</div>
            <h2 class="vs-section-title">Three steps from raw transcripts to verified intelligence</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s1, s2, s3 = st.columns(3, gap="large")
    steps = [
        (
            "STEP 01",
            "Add videos",
            "Paste YouTube URLs or upload timestamped transcript files (.srt, .vtt, .txt, .json) into an isolated workspace.",
            "blue",
        ),
        (
            "STEP 02",
            "Investigate questions",
            "Run Hybrid, Semantic, or Keyword evidence retrieval, generate cited answers, compare speakers, and inspect candidate conflicts.",
            "violet",
        ),
        (
            "STEP 03",
            "Verify findings",
            "Trace every claim along the Evidence Trail down to exact segment IDs, YouTube timestamps, Knowledge Map nodes, and exportable briefs.",
            "green",
        ),
    ]
    for col, (tag, heading, copy, tone) in zip((s1, s2, s3), steps, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="vs-card" style="height:100%;">
                    <div style="margin-bottom:0.55rem;">{status_pill_html(tag, tone)}</div>
                    <h4 style="margin:0 0 0.45rem 0;">{esc(heading)}</h4>
                    <p style="font-size:0.9rem;color:#cbd5e1;margin:0;">{esc(copy)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_technical_depth() -> None:
    st.markdown(
        """
        <div class="vs-section-head">
            <div class="vs-section-kicker">Architecture Depth</div>
            <h2 class="vs-section-title">End-to-end engineering pipeline</h2>
            <p class="vs-section-desc">
                Every stage enforces typed boundaries, workspace isolation, and safe quota degradation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    stages = [
        ("Transcript Ingestion", "URL canonicalization, caption extraction, cleaner & 5 MiB upload fallback"),
        ("Embedding Generation", "1536d L2-normalized gemini-embedding-001 with resumable batch tracking & jittered 429 cooldowns"),
        ("pgvector HNSW Index", "Cosine similarity search over workspace-filtered transcript vectors in Neon PostgreSQL 18"),
        ("PostgreSQL FTS", "simple-config tsvector GIN index with quorum, IDF, bigram & neighbor-window ranking"),
        ("Reciprocal Rank Fusion", "Scale-invariant rank merging plus single-roundtrip SQL ROW_NUMBER() multi-video partitioning"),
        ("Evidence Retriever", "Deduplicates candidate context, logs per-stage latencies, and verifies selected video ownership"),
        ("Citation Validator", "Enforces strict E1..En mapping to persisted database segments and abstains on gaps"),
        ("Knowledge Graph", "Canonical entity resolution and composite-FK-protected provenance edges across workspace videos"),
        ("Research Generation", "Structured single-video and comparative brief synthesis with Markdown & XSS-escaped HTML export"),
    ]
    cols = st.columns(3, gap="medium")
    for idx, (name, desc) in enumerate(stages):
        with cols[idx % 3]:
            st.markdown(
                f"""
                <div class="vs-card" style="margin-bottom:0.75rem;padding:0.95rem 1.05rem;">
                    <div class="vs-mono" style="font-size:0.72rem;color:#60a5fa;margin-bottom:0.25rem;">0{idx + 1}</div>
                    <div style="font-weight:600;color:#f8fafc;font-size:0.95rem;margin-bottom:0.25rem;">{esc(name)}</div>
                    <div style="font-size:0.84rem;color:#94a3b8;line-height:1.45;">{esc(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_benchmark_showcase(on_launch: Callable[[str], None]) -> None:
    st.markdown('<div id="research"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="vs-section-head">
            <div class="vs-section-kicker">Saved Evaluation Results</div>
            <h2 class="vs-section-title">Measured retrieval benchmarks on isolated multi-creator video corpora</h2>
            <p class="vs-section-desc">
                Figures below are read directly from versioned JSON reports saved in <code>eval/reports/</code> on <code>eval-corpus-v2</code> (5 videos, 1,178 embedded segments).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kw_summary, sem_hyb_summary = load_saved_benchmark_summaries()
    if not kw_summary or not sem_hyb_summary:
        st.info("Saved Day 7 benchmark artifacts are unavailable in this runtime environment.")
        return

    kw_runs = kw_summary.get("runs", []) or []
    sh_runs = sem_hyb_summary.get("runs", []) or []

    rows_html: list[str] = []
    for ds_id, label in [
        ("vidscope_gold_v2", "General Multi-Video QA (17 scored / 3 skipped)"),
        ("vidscope_contradictions_v2", "Contradictions Corpus (8 scored / 2 skipped)"),
        ("vidscope_kg_gold_v2", "Knowledge Graph Corpus (8 scored / 1 skipped)"),
    ]:
        for mode_label, source_runs, mode_key, note in [
            ("Keyword FTS", kw_runs, "keyword", "PostgreSQL 18 GIN"),
            ("Semantic pgvector", sh_runs, "semantic", "36 cold embed calls"),
            ("Hybrid RRF (k=60)", sh_runs, "hybrid", "36 cached query vecs"),
        ]:
            entry = _metric_lookup(source_runs, ds_id, mode_key)
            if not entry:
                continue
            m = entry.get("aggregate_metrics", {}) or {}
            mrr = f"{m['mrr']:.4f}" if "mrr" in m else "n/a"
            r10 = f"{m['recall@10']:.4f}" if "recall@10" in m else "n/a"
            ndcg10 = f"{m['ndcg@10']:.4f}" if "ndcg@10" in m else "n/a"
            lat = (
                f"{entry['telemetry_mean_ms']:.1f} ms"
                if entry.get("telemetry_mean_ms") is not None
                else "n/a"
            )
            rows_html.append(
                f"<tr style='border-bottom:1px solid rgba(148,163,184,0.12);'>"
                f"<td style='padding:0.58rem 0.65rem;color:#f8fafc;font-weight:500;'>{esc(label)}</td>"
                f"<td style='padding:0.58rem 0.65rem;color:#93c5fd;'>{esc(mode_label)}</td>"
                f"<td style='padding:0.58rem 0.65rem;font-family:var(--vs-font-mono);color:#f8fafc;text-align:right;'>{mrr}</td>"
                f"<td style='padding:0.58rem 0.65rem;font-family:var(--vs-font-mono);color:#cbd5e1;text-align:right;'>{r10}</td>"
                f"<td style='padding:0.58rem 0.65rem;font-family:var(--vs-font-mono);color:#cbd5e1;text-align:right;'>{ndcg10}</td>"
                f"<td style='padding:0.58rem 0.65rem;font-family:var(--vs-font-mono);color:#94a3b8;text-align:right;'>{lat}</td>"
                f"<td style='padding:0.58rem 0.65rem;color:#94a3b8;font-size:0.8rem;'>{esc(note)}</td>"
                f"</tr>"
            )

    table_html = (
        '<div class="vs-card" style="overflow-x:auto;">'
        '<table style="width:100%;border-collapse:collapse;font-size:0.86rem;">'
        '<thead><tr style="border-bottom:1px solid rgba(148,163,184,0.25);text-align:left;color:#94a3b8;font-size:0.76rem;text-transform:uppercase;letter-spacing:0.05em;">'
        '<th style="padding:0.55rem 0.65rem;">v2.0.0 Dataset</th>'
        '<th style="padding:0.55rem 0.65rem;">Retrieval Mode</th>'
        '<th style="padding:0.55rem 0.65rem;text-align:right;">MRR</th>'
        '<th style="padding:0.55rem 0.65rem;text-align:right;">Recall@10</th>'
        '<th style="padding:0.55rem 0.65rem;text-align:right;">nDCG@10</th>'
        '<th style="padding:0.55rem 0.65rem;text-align:right;">Mean Latency</th>'
        '<th style="padding:0.55rem 0.65rem;">Measurement Note</th>'
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

    st.caption(
        "Methodology & Limitations: 36 non-pending queries executed per mode (33 scored + 3 empty-relevance examples excluded from ranking denominators; "
        "pending annotations VG-14, CONTRA-06, and KG-06 remain skipped). Hybrid ran sequentially after Semantic in-process, reusing Semantic's 36 cached query vectors "
        "via LRU cache; cold Hybrid calls include one Gemini query embedding round-trip. Small sample benchmark (33 scored queries) measures retrieval ranking fidelity, not universal end-to-end LLM accuracy."
    )

    if st.button("Open Full Evaluation Center", key="landing_bench_open"):
        on_launch("evaluation")


def _render_footer() -> None:
    st.markdown(
        f"""
        <div class="vs-footer">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:1.25rem;">
                <div>
                    <div style="font-family:var(--vs-font-display);font-weight:700;color:#f8fafc;font-size:1rem;">VIDSCOPE AI</div>
                    <div style="max-width:48ch;margin-top:0.3rem;color:#94a3b8;">
                        Turn videos into verifiable intelligence. Workspace-isolated multi-video RAG, Evidence Trail,
                        Conflict Lab, Knowledge Map, and reproducible retrieval benchmarks.
                    </div>
                </div>
                <div style="display:flex;gap:1.5rem;flex-wrap:wrap;align-items:center;">
                    <a href="{GITHUB_REPO_URL}" target="_blank" rel="noopener noreferrer" style="color:#93c5fd;text-decoration:none;">GitHub Repository</a>
                    <a href="{GITHUB_README_URL}" target="_blank" rel="noopener noreferrer" style="color:#93c5fd;text-decoration:none;">Documentation (README)</a>
                    <a href="{GITHUB_ARCH_URL}" target="_blank" rel="noopener noreferrer" style="color:#93c5fd;text-decoration:none;">System Architecture</a>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_landing_page(*, on_launch: Callable[[str], None]) -> None:
    """Render Experience A: Public SaaS landing website for VIDSCOPE AI."""
    _render_topnav(on_launch)
    _render_hero(on_launch)
    _render_product_preview(on_launch)
    _render_capabilities()
    _render_how_it_works()
    _render_technical_depth()
    _render_benchmark_showcase(on_launch)
    _render_footer()
