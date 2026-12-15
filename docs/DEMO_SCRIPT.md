# VIDSCOPE AI — 3–5 Minute Portfolio Demonstration Script & Shot List

**Recording Status:** Script and static UI screenshots captured (`docs/assets/`); live video/audio recording is not included because headless environment tooling does not capture voiceover video files.

---

## Target Timing: 4 Minutes 15 Seconds

### Shot 1 (0:00–0:35) — Problem Statement & Live App Architecture
- **Screen:** `docs/assets/01_main_ingestion.png` (`YouTube URL Ingestion` tab + left `System Status` sidebar).
- **Narration:**
  > "Basic single-document RAG breaks down quickly on educational or technical video playlists: timestamps get lost, unrelated videos bleed together, and models confidently fabricate answers when captions lack evidence. VIDSCOPE AI solves this with workspace-isolated YouTube ingestion on Neon PostgreSQL 18 with `pgvector`, hybrid Reciprocal Rank Fusion search, citation-bound Q&A, a provenance-verified knowledge graph, and an offline-deterministic evaluation harness."
- **Highlight on Screen:** Point out green `Neon PostgreSQL: Connected (neondb)` and `pgvector Extension: Enabled (v0.8.7)` status indicators.

### Shot 2 (0:35–1:15) — Multi-Video Ingestion & Timestamped Transcript Library
- **Screen:** `docs/assets/02_ingested_library.png` and `docs/assets/02b_transcript_segments.png`.
- **Narration:**
  > "Here in the Ingested Library for `Evaluation Corpus v2`, we have five real lectures across two creators—3Blue1Brown Chapters 1–3 and StatQuest's Gradient Descent and Backpropagation series—totalling 1,178 preserved segments. Every row retains exact start/end times and direct YouTube timestamp jump URLs, alongside a 5 MB `.srt`/`.vtt`/`.txt`/`.json` upload fallback whenever captions are unavailable."

### Shot 3 (1:15–2:00) — Relaxed Full-Text Keyword Search & Latency Diagnostics
- **Screen:** `docs/assets/03_keyword_search_results.png`.
- **Narration:**
  > "Earlier in Day 5 benchmarking, naive PostgreSQL `websearch_to_tsquery` returned zero recall because short 63-character caption segments rarely contain every word of a natural-language question simultaneously. On Day 6 we rebuilt query formulation with stopword pruning, relaxed `OR` recall, quorum gating, IDF, bigrams, and correlated neighbor-window scoring. Searching 'stochastic gradient descent mini-batches' across all five videos now immediately retrieves the exact Chapter 3 segments with sub-second latency."

### Shot 4 (2:00–2:45) — Evidence-Grounded Q&A, Comparison & Contradiction Analysis
- **Screen:** `docs/assets/04_research_intelligence.png`.
- **Narration:**
  > "In Research Intelligence, `MultiVideoEvidenceRetriever` deduplicates evidence scoped to the active workspace and selected videos before prompting Gemini. Model citations use temporary `E1..En` tokens resolved deterministically against Neon segment IDs inside `CitationValidator`—preventing invented timestamps or cross-workspace leakage—and explicitly abstains when evidence is insufficient."

### Shot 5 (2:45–3:25) — Workspace Knowledge Graph & Cited Research Reports
- **Screen:** `docs/assets/05_knowledge_graph.png` and `docs/assets/06_research_reports.png`.
- **Narration:**
  > "Knowledge extraction stores entities, edges, and supporting excerpts normalized by surface name in PostgreSQL tables (`0004_knowledge_graph_reports`) with composite workspace foreign keys. Research Reports separate direct transcript claims from paraphrased or model-inferred synthesis and export cleanly to Markdown or XSS-escaped standalone HTML."

### Shot 6 (3:25–4:15) — Versioned Gold Benchmarks & Honest Engineering Closure
- **Screen:** `docs/assets/07_evaluation_datasets.png` and `docs/assets/07b_evaluation_benchmarks_measured.png`.
- **Narration:**
  > "Finally, VIDSCOPE AI includes a zero-API offline evaluation framework (`tests/evaluation`—132 tests passing, 240 non-integration tests total) with SHA-256 dataset checksums across `v1.1.0` and `v2.0.0` datasets. Keyword MRR improved from `0.000` on Day 5 to `0.847` on `v1.1.0` and `0.765` across our 5-video `v2.0.0` corpus. Where Gemini Free Tier daily quota (`1,000` embed requests/day) halted indexing at `900/1,178` segments, the pipeline failed gracefully and the benchmark dashboard marks live Semantic and Hybrid runs as unavailable rather than fabricating metrics. Thanks for watching."
