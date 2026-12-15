# VIDSCOPE AI — Day 7 Gemini Quota Root-Cause Report

**Date:** 2026-12-15 (`13:33+05:30` / `08:03Z`)  
**Workspace:** `eval-corpus-v2` (`f120db6e-45eb-4943-bb35-aad1a70f69f7`)  
**Embedding Model / Dimension:** `gemini-embedding-001` / `1536` (`RETRIEVAL_DOCUMENT`, L2-normalized)

---

## 1. Confirmed Facts vs. Provider Assumptions

### Confirmed Facts (Observed from Gemini Responses, Neon Timestamps & Code)

1. **Exact Quota Metric Exhausted:**
   - Error HTTP code / gRPC status: `429` / `RESOURCE_EXHAUSTED`
   - Provider quota metric: `generativelanguage.googleapis.com/embed_content_free_tier_requests`
   - Limit: `1000`
   - Backend quota model bucket: `gemini-embedding-1.0` (backing `gemini-embedding-001`)
   - Provider description: `"Embed content requests per day limit exceeded on Free Tier."`
2. **Scope of Quota Exhaustion (Daily Request Quota vs. RPM/TPM):**
   - Earlier `13:20:32+05:30` (`07:50:32Z`) failure was **Daily Free Tier Request Quota exhaustion**, NOT a transient RPM/TPM spike or invalid-model block, and explicitly reported `Please retry in 9m29.249830813s.`.
   - `07:50:32Z + 9m29s = 08:00:01Z`, which equals **`00:00:01 PST` (`America/Los_Angeles` midnight)** — Google Gemini API's daily quota reset window.
3. **Post-Reset Verification:**
   - At `2026-12-15T08:02:21Z` (`13:32:21+05:30`), a single-item diagnostic call (`models.embed_content`) succeeded cleanly (`PROBE_STATUS: SUCCEEDED len: 1536`), confirming the Free Tier daily counter has reset and the API key/model/project remain valid.
4. **How Batch Requests Consume Daily Quota (`embed_content_free_tier_requests`):**
   - Although `GeminiEmbeddingService.embed_documents()` sends up to `batch_size=50` segment texts in one `models.embed_content(contents=[...])` call, Neon timestamps show:
     - `06:58:04Z`–`07:04:03Z`: `900` segments (`18` batches of `50`: `286 + 151 + 242 + 221`) completed cleanly.
     - `07:38:37Z`: `50` additional segments (`IHZwWFHWa-w`, `221 -> 271`) completed cleanly before the remaining `228` failed with `limit: 1000`.
   - Each text item inside `contents=[...]` counts as `1` embedded content request against `embed_content_free_tier_requests` (`limit: 1000` per day), so `950` segment items + prior same-day query/probe calls exhausted the `1,000`/day ceiling before the final `228` segments could complete.
5. **No Unnecessary Re-Embedding of Completed Rows & Prompt Persistence:**
   - `VideoRepository.fetch_segments_needing_embeddings()` fetches only rows where `embedding_status IN ('pending', 'failed')` (or `completed` with `NULL` vector), and `TranscriptEmbeddingPipeline._persist_batch_success()` calls `session_scope(...)` to commit each completed batch immediately before requesting the next batch.
   - All `950` completed rows in `eval-corpus-v2` and all `592` rows in `Default Workspace` have non-null `1536`-dimensional vectors and zero `(video_id, seq_idx)` duplicates.

### Inferences & Unexposed Provider Internals

- Exact **Google Cloud Project / API key billing scope** is inferred as Free Tier per-project/key based on Google's `free_tier_requests` metric name (`generativelanguage.googleapis.com/embed_content_free_tier_requests`); direct Google Cloud Billing Console quota tables are not exposed via the Gemini API key alone.
- Whether the `07:38:37Z` recovery of `+50` items (`900 -> 950`) came from an earlier rolling/initial burst limit releasing or mixed RPM/RPD buckets cannot be independently queried from Gemini without Cloud Monitoring access, though both errors ultimately reported the `1000` daily Free Tier ceiling with a `08:00:01Z` (`00:00:01 PST`) reset timestamp.

---

## 2. Pipeline & Retry Defects Identified During Audit

1. **Missing Jitter on Transient Exponential Backoff (`src/vidscope/core/gemini_retry.py`):**
   - `wait_for_gemini_retry()` previously used `tenacity.wait_exponential(...)` with no random jitter, and server `retry_after_sec` added a fixed `+1.0s` capped at `65.0s`.
2. **Error Truncation Could Hide Trailing Cooldown Hints in DB (`src/vidscope/db/repository.py` & `embeddings.py`):**
   - `mark_segment_embeddings_failed()` truncates `embedding_error` to `500` characters (`[:500]`). Long Gemini `RESOURCE_EXHAUSTED` payloads exceed `500` chars, clipping the trailing `"Please retry in ..."` sentence in `transcript_segments.embedding_error`, and `EmbeddingQuotaExhaustedError.hint` did not include `extract_retry_after_display()` (unlike `GeminiStructuredClient`).
3. **Aggressive Default Batch Size & Zero Inter-Batch Pacing (`src/vidscope/core/config.py`, `embedding_pipeline.py`):**
   - Default `EMBEDDING_BATCH_SIZE=50` with zero delay between consecutive batches bursts `50` items per HTTP call back-to-back, increasing exposure to transient Free Tier RPM/TPM throttling on batch 2–3 even when daily RPD quota is available.
   - `TranscriptEmbeddingPipeline` halted the entire run identically on transient `EmbeddingRateLimitError` and hard `EmbeddingQuotaExhaustedError`, without optional inter-batch pacing (`batch_delay_seconds`) or defensive deduplication/already-completed skip checks if duplicate `SegmentForEmbedding` IDs are ever returned by a mock/repository.
