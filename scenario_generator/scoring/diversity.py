"""Diversity Score — mean pairwise Jaccard distance across scenario descriptions.

Jaccard acts as a "glitch detector" for repetitive text.  Structural diversity
is already guaranteed by the graph-first approach; this catches cases where
the LLM produces nearly identical wording across different paths.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import Any

_STOP_WORDS: set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "and", "but", "or", "nor", "not", "so", "yet",
    "both", "either", "neither", "each", "every", "all", "any", "few",
    "more", "most", "other", "some", "such", "no", "only", "own", "same",
    "than", "too", "very", "just", "that", "this", "it", "its", "they",
    "them", "their", "we", "our", "you", "your", "he", "she", "his", "her",
}


def _tokenize(text: str) -> set[str]:
    """Lowercase, strip punctuation, remove stop words."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if t not in _STOP_WORDS and len(t) > 1}


def _jaccard_distance(a: set[str], b: set[str]) -> float:
    """1 - Jaccard similarity.  Returns 1.0 if both sets are empty."""
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return 1.0 - len(a & b) / len(union)


def compute_diversity_score(scenarios: list[dict[str, Any]]) -> float:
    """Return mean pairwise Jaccard distance across scenarioDescriptions.

    Range: 0.0 (all identical) to 1.0 (perfectly diverse).
    Returns 1.0 for 0 or 1 scenarios (trivially diverse).
    """
    descriptions = [
        s.get("scenarioDescription", "") for s in scenarios
    ]

    if len(descriptions) <= 1:
        return 1.0

    token_sets = [_tokenize(d) for d in descriptions]

    distances = [
        _jaccard_distance(a, b)
        for a, b in combinations(token_sets, 2)
    ]

    return sum(distances) / len(distances) if distances else 1.0
