"""Deterministic, parameterized natural-language query analysis and lexical re-ranking for FTS."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:x[a-z0-9]+)?")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_EXPLICIT_WEBSEARCH_RE = re.compile(r'(?:"[^"]+"|\s+OR\s+|\s-\w+)')
_DIMENSION_PAIR_RE = re.compile(r"^(\d+)x(\d+)$")

_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "across",
        "actually",
        "after",
        "again",
        "against",
        "all",
        "almost",
        "alone",
        "along",
        "already",
        "also",
        "although",
        "always",
        "among",
        "an",
        "and",
        "another",
        "any",
        "are",
        "around",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "cant",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "done",
        "down",
        "during",
        "each",
        "either",
        "else",
        "enough",
        "even",
        "every",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "however",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "less",
        "many",
        "may",
        "might",
        "more",
        "most",
        "much",
        "must",
        "neither",
        "never",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "rather",
        "really",
        "roughly",
        "same",
        "she",
        "should",
        "since",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "though",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "within",
        "without",
        "would",
        "you",
        "your",
    }
)

_META_FRAMING_WORDS = frozenset(
    {
        "according",
        "chapter",
        "chapters",
        "compare",
        "comparison",
        "concept",
        "concepts",
        "connect",
        "contrast",
        "correspond",
        "describe",
        "differ",
        "difference",
        "disagree",
        "discussed",
        "discussion",
        "example",
        "explain",
        "explained",
        "explaination",
        "framing",
        "guarantee",
        "help",
        "identify",
        "mentioned",
        "mentioning",
        "occur",
        "point",
        "question",
        "regarding",
        "role",
        "section",
        "segment",
        "segments",
        "speaker",
        "speakers",
        "state",
        "stating",
        "summarize",
        "summary",
        "talk",
        "topic",
        "transcript",
        "transcripts",
        "versus",
        "video",
        "videos",
    }
)

_NON_INFLECTING_SHORT_WORDS = frozenset({"bias", "loss", "axis", "basis", "this", "plus", "less"})


def _safe_identifier(token: str) -> str:
    """Keep strictly safe lowercase alphanumeric tokens so tsquery syntax is never broken."""
    cleaned = re.sub(r"[^a-z0-9_]", "", token.lower())
    return cleaned


def _expand_inflections(token: str) -> tuple[str, ...]:
    """Generate conservative morphological siblings for PostgreSQL 'simple' tsvector matching."""
    tok = _safe_identifier(token)
    if not tok:
        return ()

    variants: list[str] = [tok]
    seen = {tok}

    def _add(candidate: str) -> None:
        safe = _safe_identifier(candidate)
        if len(safe) >= 2 and safe not in seen:
            seen.add(safe)
            variants.append(safe)

    dim_match = _DIMENSION_PAIR_RE.match(tok)
    if dim_match:
        _add(dim_match.group(1))
        if dim_match.group(2) != dim_match.group(1):
            _add(dim_match.group(2))
        return tuple(variants)

    if tok.isdigit() or len(tok) <= 2:
        return tuple(variants)

    # Regular plural <-> singular
    if tok.endswith("ies") and len(tok) > 4:
        _add(tok[:-3] + "y")
    elif tok.endswith("es") and len(tok) > 4:
        _add(tok[:-2])
        _add(tok[:-1])
    elif tok.endswith("s") and not tok.endswith("ss") and tok not in _NON_INFLECTING_SHORT_WORDS and len(tok) > 3:
        _add(tok[:-1])
    elif not tok.endswith("s"):
        if tok.endswith(("s", "sh", "ch", "x", "z")):
            _add(tok + "es")
        elif tok.endswith("y") and len(tok) > 3 and tok[-2] not in "aeiou":
            _add(tok[:-1] + "ies")
        else:
            _add(tok + "s")

    # Gerunds / participles / agentive suffixes
    if tok.endswith("ing") and len(tok) > 5:
        stem = tok[:-3]
        _add(stem)
        _add(stem + "e")
        _add(stem + "s")
    elif tok.endswith("ed") and len(tok) > 4:
        stem = tok[:-2]
        _add(stem)
        _add(stem + "e")
        _add(tok[:-1])
    elif tok.endswith("ation") and len(tok) > 7:
        stem = tok[:-5]
        _add(stem + "e")
        _add(stem + "ize")
        _add(stem + "izing")
        _add(stem + "ate")
    elif tok.endswith("ment") and len(tok) > 6:
        _add(tok[:-4])
    elif tok.endswith("ly") and len(tok) > 5:
        _add(tok[:-2])
    elif tok.endswith("er") and len(tok) > 5:
        _add(tok[:-2])
        _add(tok[:-1])
    elif tok.endswith("ers") and len(tok) > 6:
        _add(tok[:-3])
        _add(tok[:-2])
        _add(tok[:-1])
    elif len(tok) >= 4 and tok.endswith("e") and not tok.endswith(("ee", "ie")):
        _add(tok[:-1] + "ing")
        _add(tok + "d")
    elif len(tok) >= 4 and tok.isalpha() and not tok.endswith(("s", "y")):
        _add(tok + "ing")
        _add(tok + "ed")

    return tuple(variants[:8])


def _canonical_stem(token: str) -> str:
    tok = _safe_identifier(token)
    if tok.isdigit() or len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        return tok[:-3]
    if tok.endswith("es") and len(tok) > 4 and tok[:-2].endswith(("s", "sh", "ch", "x", "z")):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and tok not in _NON_INFLECTING_SHORT_WORDS:
        return tok[:-1]
    return tok


@dataclass(frozen=True, slots=True)
class QueryConcept:
    """Normalized concept group with safe inflection variants for lexical matching."""

    stem: str
    variants: tuple[str, ...]
    weight: float
    is_numeric_or_code: bool


@dataclass(frozen=True, slots=True)
class KeywordQueryPlan:
    """Parameterized query plan preserving WebSearch operators and relaxed natural-language concepts."""

    raw_query: str
    use_explicit_websearch: bool
    concepts: tuple[QueryConcept, ...]
    or_tsquery: str
    phrases: tuple[str, ...]
    min_concept_quorum: int


@dataclass(frozen=True, slots=True)
class ScoredLexicalCandidate:
    """Interpretable lexical match breakdown for deterministic keyword ranking."""

    segment_id: int
    video_id: str
    seq_idx: int
    combined_score: float
    matched_concepts: int
    total_concepts: int
    phrase_matches: int
    fts_rank: float


def normalize_text_tokens(text: str) -> set[str]:
    """Extract normalized alphanumeric tokens matching PostgreSQL 'simple' tokenization."""
    cleaned = unicodedata.normalize("NFKC", text or "").lower()
    cleaned = _THOUSANDS_COMMA_RE.sub("", cleaned)
    raw_tokens = _TOKEN_RE.findall(cleaned)
    tokens: set[str] = set()
    for tok in raw_tokens:
        safe = _safe_identifier(tok)
        if safe:
            tokens.add(safe)
        dim = _DIMENSION_PAIR_RE.match(safe)
        if dim:
            tokens.add(dim.group(1))
            tokens.add(dim.group(2))
    return tokens


def build_keyword_query_plan(query: str) -> KeywordQueryPlan:
    """Build a safe, SQL-injection-free PostgreSQL FTS plan from a user query."""
    cleaned_raw = unicodedata.normalize("NFKC", (query or "").strip())
    if not cleaned_raw:
        return KeywordQueryPlan(
            raw_query="",
            use_explicit_websearch=False,
            concepts=(),
            or_tsquery="",
            phrases=(),
            min_concept_quorum=1,
        )

    use_explicit = bool(_EXPLICIT_WEBSEARCH_RE.search(cleaned_raw))
    normalized = _THOUSANDS_COMMA_RE.sub("", cleaned_raw.lower())
    raw_tokens = [_safe_identifier(tok) for tok in _TOKEN_RE.findall(normalized)]
    raw_tokens = [tok for tok in raw_tokens if tok]

    # Drop generic English stopwords first
    non_stop = [
        tok
        for tok in raw_tokens
        if tok not in _ENGLISH_STOPWORDS and (len(tok) >= 2 or tok.isdigit())
    ]
    if not non_stop:
        non_stop = [tok for tok in raw_tokens if len(tok) >= 2 or tok.isdigit()]

    # Drop meta-question words only when multiple real domain terms remain
    content_tokens = [tok for tok in non_stop if tok not in _META_FRAMING_WORDS]
    if len(content_tokens) < 2 and len(non_stop) >= 1:
        content_tokens = non_stop

    # Deduplicate by canonical stem while preserving order
    concepts: list[QueryConcept] = []
    seen_stems: set[str] = set()
    for tok in content_tokens:
        stem = _canonical_stem(tok)
        if not stem or stem in seen_stems:
            continue
        seen_stems.add(stem)
        is_num_code = any(ch.isdigit() for ch in tok) or ("_" in tok) or ("x" in tok and any(c.isdigit() for c in tok))
        weight = 1.45 if is_num_code else (1.25 if len(tok) >= 7 else 1.0)
        variants = _expand_inflections(tok)
        if variants:
            concepts.append(
                QueryConcept(
                    stem=stem,
                    variants=variants,
                    weight=weight,
                    is_numeric_or_code=is_num_code,
                )
            )
        if len(concepts) >= 14:
            break

    all_variants: list[str] = []
    seen_var: set[str] = set()
    for concept in concepts:
        for var in concept.variants:
            if var not in seen_var:
                seen_var.add(var)
                all_variants.append(var)

    # Extract meaningful content bigrams + quoted phrases for precision boosting
    phrases: list[str] = []
    seen_phrases: set[str] = set()
    for quoted in _QUOTED_PHRASE_RE.findall(cleaned_raw.lower()):
        q_clean = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", quoted)).strip()
        if q_clean and q_clean not in seen_phrases:
            seen_phrases.add(q_clean)
            phrases.append(q_clean)

    for idx in range(len(content_tokens) - 1):
        a, b = content_tokens[idx], content_tokens[idx + 1]
        if a != b and not (a.isdigit() and b.isdigit()):
            bigram = f"{a} {b}"
            if bigram not in seen_phrases:
                seen_phrases.add(bigram)
                phrases.append(bigram)
            if len(phrases) >= 8:
                break

    concept_count = len(concepts)
    if concept_count <= 2:
        quorum = 1
    elif concept_count <= 4:
        quorum = 2
    else:
        quorum = max(2, min(4, math.ceil(concept_count * 0.25)))

    return KeywordQueryPlan(
        raw_query=cleaned_raw,
        use_explicit_websearch=use_explicit,
        concepts=tuple(concepts),
        or_tsquery=" | ".join(all_variants),
        phrases=tuple(phrases),
        min_concept_quorum=quorum,
    )


def score_and_rank_candidates(
    plan: KeywordQueryPlan,
    candidates: Sequence[tuple[int, str, int, str, float]],
    *,
    neighbor_texts: dict[tuple[str, int], str] | None = None,
    limit: int = 10,
) -> list[ScoredLexicalCandidate]:
    """Re-rank SQL FTS candidate rows using concept quorum, rarity IDF, bigrams, and neighbor window.

    ``candidates`` entries are ``(segment_id, video_id, seq_idx, cleaned_text, fts_rank)``.
    """
    if not candidates or not plan.concepts:
        return []

    neighbor_map = neighbor_texts or {}
    concept_df: Counter[str] = Counter()
    row_data: list[tuple[int, str, int, float, set[str], str]] = []

    for seg_id, video_id, seq_idx, cleaned_text, fts_rank in candidates:
        toks = normalize_text_tokens(cleaned_text)
        norm_text = " ".join(
            re.sub(r"[^a-z0-9\s]", " ", _THOUSANDS_COMMA_RE.sub("", (cleaned_text or "").lower())).split()
        )
        for concept in plan.concepts:
            if any(v in toks for v in concept.variants):
                concept_df[concept.stem] += 1
        row_data.append((seg_id, video_id, seq_idx, float(fts_rank), toks, norm_text))

    n_docs = max(len(row_data), 1)
    total_possible_weight = sum(
        concept.weight * math.log((n_docs + 1.5) / (concept_df.get(concept.stem, 0) + 0.5) + 1.0)
        for concept in plan.concepts
    ) or 1.0

    scored: list[ScoredLexicalCandidate] = []
    for seg_id, video_id, seq_idx, fts_rank, toks, norm_text in row_data:
        matched_stems: list[str] = []
        matched_weight = 0.0
        has_rare_or_num = False

        for concept in plan.concepts:
            if any(v in toks for v in concept.variants):
                matched_stems.append(concept.stem)
                df = concept_df.get(concept.stem, 0)
                idf = math.log((n_docs + 1.5) / (df + 0.5) + 1.0)
                matched_weight += concept.weight * idf
                if concept.is_numeric_or_code or (df <= max(2, int(n_docs * 0.15)) and len(concept.stem) >= 5):
                    has_rare_or_num = True

        matched_count = len(matched_stems)
        if matched_count == 0:
            continue

        phrase_hits = sum(1 for phrase in plan.phrases if phrase in norm_text)

        # Adjacent segment window support (for short YouTube caption slices across seq_idx +- 1)
        neighbor_bonus_count = 0
        if neighbor_map:
            prev_text = neighbor_map.get((video_id, seq_idx - 1), "")
            next_text = neighbor_map.get((video_id, seq_idx + 1), "")
            adj_toks = normalize_text_tokens(f"{prev_text} {next_text}")
            matched_set = set(matched_stems)
            for concept in plan.concepts:
                if concept.stem not in matched_set and any(v in adj_toks for v in concept.variants):
                    neighbor_bonus_count += 1

        effective_hits = matched_count + (1 if neighbor_bonus_count >= 2 else 0)
        passes_quorum = (
            matched_count >= plan.min_concept_quorum
            or (len(plan.concepts) <= 2 and matched_count >= 1)
            or (phrase_hits >= 1 and matched_count >= 2)
            or (
                effective_hits >= plan.min_concept_quorum
                and matched_count >= 1
                and (has_rare_or_num or phrase_hits >= 1 or matched_count >= 2)
            )
        )
        if not passes_quorum:
            continue

        coverage_score = matched_weight / total_possible_weight
        phrase_boost = min(0.45, phrase_hits * 0.20)
        neighbor_boost = min(0.15, neighbor_bonus_count * 0.05)
        normalized_fts = fts_rank / (1.0 + fts_rank) if fts_rank > 0.0 else 0.0
        combined = round(
            coverage_score + phrase_boost + neighbor_boost + 0.25 * normalized_fts,
            6,
        )
        scored.append(
            ScoredLexicalCandidate(
                segment_id=seg_id,
                video_id=video_id,
                seq_idx=seq_idx,
                combined_score=max(0.0001, combined),
                matched_concepts=matched_count,
                total_concepts=len(plan.concepts),
                phrase_matches=phrase_hits,
                fts_rank=fts_rank,
            )
        )

    scored.sort(
        key=lambda item: (
            -item.combined_score,
            -item.matched_concepts,
            -item.phrase_matches,
            -item.fts_rank,
            item.segment_id,
        )
    )
    return scored[: max(1, limit)]


def iter_safe_variants(plan: KeywordQueryPlan) -> Iterable[str]:
    """Yield sanitized query terms present in a KeywordQueryPlan."""
    for concept in plan.concepts:
        yield from concept.variants


__all__ = [
    "KeywordQueryPlan",
    "QueryConcept",
    "ScoredLexicalCandidate",
    "build_keyword_query_plan",
    "iter_safe_variants",
    "normalize_text_tokens",
    "score_and_rank_candidates",
]
