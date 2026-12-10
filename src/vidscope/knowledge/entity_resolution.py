"""Context-aware canonical entity and concept resolution with auditable merge records."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from vidscope.knowledge.models import NodeType, ResolutionMergeRecord

_PUNCT_SPACE_RE = re.compile(r"[^\w\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Conservative domain acronym table: abbreviation_key -> (canonical_key, canonical_display, context_keywords, conflict_keywords)
_ABBREVIATION_RULES: dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...]]] = {
    "ai": (
        "artificial intelligence",
        "Artificial Intelligence",
        ("intelligence", "neural", "learning", "model", "agent", "cognitive", "machine"),
        ("adobe", "illustrator", "avian", "influenza", "insemination", "adobe illustrator"),
    ),
    "ml": (
        "machine learning",
        "Machine Learning",
        ("learning", "model", "training", "neural", "regression", "gradient", "dataset"),
        ("milliliter", "milliliters", "markup language", "mailing list"),
    ),
    "dl": (
        "deep learning",
        "Deep Learning",
        ("neural", "layer", "network", "backpropagation", "gradient", "weights"),
        ("download", "driver", "license", "deciliter"),
    ),
    "sgd": (
        "stochastic gradient descent",
        "Stochastic Gradient Descent",
        ("gradient", "descent", "optimization", "loss", "cost", "mini-batch", "learning"),
        ("singapore dollar",),
    ),
    "relu": (
        "rectified linear unit",
        "Rectified Linear Unit",
        ("activation", "neuron", "layer", "sigmoid", "neural", "negative", "zero"),
        (),
    ),
    "nlp": (
        "natural language processing",
        "Natural Language Processing",
        ("language", "text", "token", "embedding", "llm", "transformer"),
        ("neuro-linguistic", "neurolinguistic"),
    ),
    "llm": (
        "large language model",
        "Large Language Model",
        ("language", "model", "token", "prompt", "transformer", "gemini", "generation"),
        ("master of laws", "legal"),
    ),
    "rag": (
        "retrieval augmented generation",
        "Retrieval-Augmented Generation",
        ("retrieval", "vector", "embedding", "search", "citation", "evidence", "llm"),
        ("red amber green", "cloth"),
    ),
}

# Only merge abbreviations within concept/technical/method categories unless exact key matches.
_ALIAS_ELIGIBLE_TYPES = frozenset(
    {NodeType.CONCEPT, NodeType.TECHNICAL_TERM, NodeType.METHOD, NodeType.PROCESS}
)


def normalize_surface_name(name: str) -> str:
    """Normalize whitespace, casing, and punctuation conservatively without losing semantics."""
    normalized = unicodedata.normalize("NFKC", (name or "").strip())
    normalized = _PUNCT_SPACE_RE.sub(" ", normalized.lower())
    normalized = _MULTI_SPACE_RE.sub(" ", normalized).strip()
    return normalized


@dataclass(frozen=True, slots=True)
class ExistingNodeCandidate:
    """Lightweight descriptor of an existing workspace node checked during resolution."""

    canonical_key: str
    canonical_name: str
    node_type: NodeType
    description: str | None = None


class EntityResolver:
    """Resolves entity/concept surface forms safely using name, type, and context."""

    def resolve(
        self,
        surface_name: str,
        node_type: NodeType,
        *,
        existing_nodes: dict[tuple[str, NodeType], ExistingNodeCandidate] | None = None,
        context_text: str = "",
    ) -> ResolutionMergeRecord:
        """Resolve a surface form into a canonical key/name without unsafe over-merging."""
        cleaned_surface = _MULTI_SPACE_RE.sub(
            " ", unicodedata.normalize("NFKC", (surface_name or "").strip())
        )
        key = normalize_surface_name(cleaned_surface)
        if not key:
            raise ValueError("Cannot resolve an empty node surface name.")

        existing = existing_nodes or {}

        # 1. Exact same (canonical_key, node_type) -> safe duplicate / case-variation merge.
        exact = existing.get((key, node_type))
        if exact is not None:
            reason = (
                "Exact canonical key and node type match."
                if exact.canonical_name == cleaned_surface
                else f"Normalized case/punctuation variation merged into '{exact.canonical_name}'."
            )
            return ResolutionMergeRecord(
                surface_name=cleaned_surface,
                canonical_key=exact.canonical_key,
                canonical_name=exact.canonical_name,
                node_type=node_type,
                merged_into_existing=True,
                reason=reason,
            )

        # 2. Check conservative domain abbreviation rules ONLY when node type & context match.
        lowered_ctx = f"{cleaned_surface} {context_text}".lower()
        if node_type in _ALIAS_ELIGIBLE_TYPES and key in _ABBREVIATION_RULES:
            target_key, target_display, positive_cues, conflict_cues = _ABBREVIATION_RULES[key]
            has_conflict = any(cue in lowered_ctx for cue in conflict_cues)
            if not has_conflict:
                candidate = existing.get((target_key, node_type))
                has_explicit_full_in_ws = candidate is not None
                has_domain_context = any(cue in lowered_ctx for cue in positive_cues)
                if has_explicit_full_in_ws and (has_domain_context or not conflict_cues):
                    return ResolutionMergeRecord(
                        surface_name=cleaned_surface,
                        canonical_key=candidate.canonical_key,
                        canonical_name=candidate.canonical_name,
                        node_type=node_type,
                        merged_into_existing=True,
                        reason=(
                            f"Contextual abbreviation '{cleaned_surface}' resolved to existing "
                            f"canonical node '{candidate.canonical_name}' ({node_type.value})."
                        ),
                    )
                if not candidate and target_key in lowered_ctx and has_domain_context:
                    return ResolutionMergeRecord(
                        surface_name=cleaned_surface,
                        canonical_key=target_key,
                        canonical_name=target_display,
                        node_type=node_type,
                        merged_into_existing=False,
                        reason=(
                            f"Explicit full form '{target_display}' and domain context found alongside "
                            f"'{cleaned_surface}'; canonicalized directly."
                        ),
                    )

        # 3. Also check reverse direction: full form arriving AFTER safe abbreviation already stored.
        if node_type in _ALIAS_ELIGIBLE_TYPES:
            for abbr_key, (target_key, target_display, _, conflict_cues) in _ABBREVIATION_RULES.items():
                if key == target_key:
                    existing_abbr = existing.get((abbr_key, node_type))
                    if existing_abbr is not None and not any(cue in lowered_ctx for cue in conflict_cues):
                        return ResolutionMergeRecord(
                            surface_name=cleaned_surface,
                            canonical_key=existing_abbr.canonical_key,
                            canonical_name=existing_abbr.canonical_name,
                            node_type=node_type,
                            merged_into_existing=True,
                            reason=(
                                f"Full form '{cleaned_surface}' matched existing abbreviation node "
                                f"'{existing_abbr.canonical_name}' with compatible type and context."
                            ),
                        )

        # 4. Keep ambiguous / different-type / distinct names separate rather than guessing.
        return ResolutionMergeRecord(
            surface_name=cleaned_surface,
            canonical_key=key,
            canonical_name=cleaned_surface,
            node_type=node_type,
            merged_into_existing=False,
            reason=f"Created/kept separate canonical key '{key}' for type '{node_type.value}'.",
        )
