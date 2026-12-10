"""Unit tests for conservative, context-aware EntityResolver."""

from __future__ import annotations

from vidscope.knowledge.entity_resolution import (
    EntityResolver,
    ExistingNodeCandidate,
    normalize_surface_name,
)
from vidscope.knowledge.models import NodeType


def test_exact_duplicates_and_case_variations_merge_safely() -> None:
    resolver = EntityResolver()
    existing = {
        ("gradient descent", NodeType.METHOD): ExistingNodeCandidate(
            canonical_key="gradient descent",
            canonical_name="Gradient Descent",
            node_type=NodeType.METHOD,
        )
    }

    exact = resolver.resolve("Gradient Descent", NodeType.METHOD, existing_nodes=existing)
    assert exact.merged_into_existing is True
    assert exact.canonical_key == "gradient descent"
    assert exact.canonical_name == "Gradient Descent"

    cased = resolver.resolve("  gradient   descent ", NodeType.METHOD, existing_nodes=existing)
    assert cased.merged_into_existing is True
    assert cased.canonical_key == "gradient descent"
    assert cased.canonical_name == "Gradient Descent"
    assert cased.surface_name == "gradient descent"


def test_abbreviations_merge_with_matching_context_and_stay_separate_on_conflict() -> None:
    resolver = EntityResolver()
    existing = {
        ("artificial intelligence", NodeType.CONCEPT): ExistingNodeCandidate(
            canonical_key="artificial intelligence",
            canonical_name="Artificial Intelligence",
            node_type=NodeType.CONCEPT,
        )
    }

    # Matching AI/neural context -> merges into Artificial Intelligence
    merged = resolver.resolve(
        "AI",
        NodeType.CONCEPT,
        existing_nodes=existing,
        context_text="Neural networks enable machine learning and cognitive AI agents.",
    )
    assert merged.merged_into_existing is True
    assert merged.canonical_key == "artificial intelligence"
    assert merged.canonical_name == "Artificial Intelligence"

    # Conflicting context (Adobe Illustrator) -> MUST NOT merge!
    conflicting = resolver.resolve(
        "AI",
        NodeType.CONCEPT,
        existing_nodes=existing,
        context_text="Open the vector artwork in Adobe Illustrator (.ai) layers.",
    )
    assert conflicting.merged_into_existing is False
    assert conflicting.canonical_key == "ai"


def test_similar_names_and_different_entity_types_remain_separate() -> None:
    resolver = EntityResolver()
    existing = {
        ("neural network", NodeType.CONCEPT): ExistingNodeCandidate(
            canonical_key="neural network",
            canonical_name="Neural Network",
            node_type=NodeType.CONCEPT,
        ),
        ("transformer", NodeType.METHOD): ExistingNodeCandidate(
            canonical_key="transformer",
            canonical_name="Transformer",
            node_type=NodeType.METHOD,
        ),
    }

    # Similar prefix ("Neuron" vs "Neural Network") must stay separate
    neuron = resolver.resolve("Neuron", NodeType.CONCEPT, existing_nodes=existing)
    assert neuron.merged_into_existing is False
    assert neuron.canonical_key == "neuron"

    # Ambiguous entity with a different type ("Transformer" entity vs method) stays separate
    power_tx = resolver.resolve(
        "Transformer",
        NodeType.ENTITY,
        existing_nodes=existing,
        context_text="Electrical substation step-down transformer.",
    )
    assert power_tx.merged_into_existing is False
    assert power_tx.node_type == NodeType.ENTITY
    assert normalize_surface_name("Retrieval-Augmented Generation") == "retrieval augmented generation"
