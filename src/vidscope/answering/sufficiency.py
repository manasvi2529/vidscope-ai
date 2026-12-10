"""Observable, deterministic evidence sufficiency evaluator independent of LLM self-confidence."""

from __future__ import annotations

from collections.abc import Sequence

from vidscope.answering.models import (
    EvidenceItem,
    EvidenceStrength,
    SufficiencyAssessment,
    SufficiencyState,
)
from vidscope.core.config import Settings, get_settings

THRESHOLDS_DOCUMENTATION = (
    "Evidence sufficiency combines observable retrieval signals rather than treating vector similarity "
    "as factual truth or probability. Defaults are calibrated for gemini-embedding-001 (1536d, L2-normalized) "
    "and PostgreSQL 'simple' FTS: min_semantic=0.64, moderate_semantic=0.68, strong_semantic=0.74. "
    "Limitations: short or translated transcripts can lower lexical FTS overlap, and vector similarity "
    "tracks topical proximity rather than claim verification."
)


class EvidenceSufficiencyEvaluator:
    """Evaluates whether retrieved transcript evidence is strong enough to ground an answer."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self.min_semantic_score = float(self._settings.sufficiency_min_semantic_score)
        self.moderate_semantic_score = float(self._settings.sufficiency_moderate_semantic_score)
        self.strong_semantic_score = float(self._settings.sufficiency_strong_semantic_score)

    def is_qualifying(self, item: EvidenceItem) -> bool:
        """Return True when a segment meets minimum semantic or lexical relevance signals."""
        has_semantic = item.semantic_score is not None and item.semantic_score >= self.min_semantic_score
        has_keyword = item.keyword_score is not None and item.keyword_score > 0.0
        if has_semantic or has_keyword:
            return True
        if item.semantic_score is None and item.keyword_score is None and item.match_source == "semantic":
            return item.score >= self.min_semantic_score
        return False

    def qualifying_video_ids(self, evidence_items: Sequence[EvidenceItem]) -> set[str]:
        """Return the subset of video IDs that contributed at least one qualifying segment."""
        return {item.video_id for item in evidence_items if self.is_qualifying(item)}

    def evaluate(
        self,
        evidence_items: Sequence[EvidenceItem],
        *,
        selected_video_ids: Sequence[str] | None = None,
        has_contradiction: bool = False,
        uncovered_aspects: Sequence[str] | None = None,
        llm_declared_insufficient: bool = False,
    ) -> SufficiencyAssessment:
        """Compute sufficiency label and missing-aspect notes from observable retrieval evidence."""
        selected_count = len(set(selected_video_ids)) if selected_video_ids else len(
            {item.video_id for item in evidence_items}
        )
        total_count = len(evidence_items)
        missing_aspects = [aspect.strip() for aspect in (uncovered_aspects or []) if aspect and aspect.strip()]

        if total_count == 0 or llm_declared_insufficient:
            if total_count == 0 and not missing_aspects:
                missing_aspects.append("No matching transcript segments were retrieved for the selected videos.")
            return SufficiencyAssessment(
                strength=EvidenceStrength.INSUFFICIENT,
                qualifying_segment_count=0,
                total_retrieved_count=total_count,
                contributing_video_count=len(self.qualifying_video_ids(evidence_items)),
                selected_video_count=selected_count,
                top_semantic_score=max(
                    (i.semantic_score for i in evidence_items if i.semantic_score is not None),
                    default=None,
                ),
                top_keyword_score=max(
                    (i.keyword_score for i in evidence_items if i.keyword_score is not None),
                    default=None,
                ),
                top_rrf_score=max(
                    (i.rrf_score for i in evidence_items if i.rrf_score is not None),
                    default=None,
                ),
                is_sufficient=False,
                sufficiency_state=SufficiencyState.INSUFFICIENT,
                missing_aspects=missing_aspects,
            )

        qualifying = [item for item in evidence_items if self.is_qualifying(item)]
        qualifying_count = len(qualifying)
        contributing_videos = {item.video_id for item in qualifying}
        contributing_count = len(contributing_videos)

        top_semantic = max(
            (i.semantic_score for i in evidence_items if i.semantic_score is not None),
            default=None,
        )
        top_keyword = max(
            (i.keyword_score for i in evidence_items if i.keyword_score is not None),
            default=None,
        )
        top_rrf = max(
            (i.rrf_score for i in evidence_items if i.rrf_score is not None),
            default=None,
        )
        has_hybrid_agreement = any(
            i.semantic_rank is not None and i.keyword_rank is not None for i in qualifying
        )

        if qualifying_count == 0:
            missing_aspects.append(
                "Retrieved segments scored below the minimum relevance threshold and had no lexical matches."
            )
            return SufficiencyAssessment(
                strength=EvidenceStrength.INSUFFICIENT,
                qualifying_segment_count=0,
                total_retrieved_count=total_count,
                contributing_video_count=0,
                selected_video_count=selected_count,
                top_semantic_score=top_semantic,
                top_keyword_score=top_keyword,
                top_rrf_score=top_rrf,
                is_sufficient=False,
                sufficiency_state=SufficiencyState.INSUFFICIENT,
                missing_aspects=missing_aspects,
            )

        if selected_count > 1 and contributing_count < selected_count:
            missing_aspects.append(
                f"Only {contributing_count} of {selected_count} selected videos contributed qualifying evidence."
            )
        if has_contradiction:
            missing_aspects.append("Sources appear to diverge or contain unresolved tension.")

        sem_val = top_semantic if top_semantic is not None else 0.0
        kw_val = top_keyword if top_keyword is not None else 0.0

        multi_video_ok = selected_count <= 1 or contributing_count >= 2
        if (
            qualifying_count >= 3
            and (sem_val >= self.strong_semantic_score or (sem_val >= self.moderate_semantic_score and has_hybrid_agreement))
            and multi_video_ok
            and not has_contradiction
            and not missing_aspects
        ):
            strength = EvidenceStrength.STRONG
        elif (
            qualifying_count >= 2
            and (sem_val >= self.moderate_semantic_score or (kw_val > 0.0 and (top_semantic is None or sem_val >= self.min_semantic_score)))
            and not (selected_count >= 2 and contributing_count == 0)
            and not has_contradiction
        ):
            strength = EvidenceStrength.MODERATE
        else:
            strength = EvidenceStrength.LIMITED

        # Important parts unsupported -> cap strength at Moderate (or Limited if weak)
        if missing_aspects and strength == EvidenceStrength.STRONG:
            strength = EvidenceStrength.MODERATE

        if has_contradiction:
            state = SufficiencyState.CONFLICTING
        elif strength == EvidenceStrength.LIMITED or bool(missing_aspects):
            state = SufficiencyState.PARTIAL
        else:
            state = SufficiencyState.SUFFICIENT

        return SufficiencyAssessment(
            strength=strength,
            qualifying_segment_count=qualifying_count,
            total_retrieved_count=total_count,
            contributing_video_count=contributing_count,
            selected_video_count=selected_count,
            top_semantic_score=top_semantic,
            top_keyword_score=top_keyword,
            top_rrf_score=top_rrf,
            is_sufficient=True,
            sufficiency_state=state,
            missing_aspects=missing_aspects,
        )
