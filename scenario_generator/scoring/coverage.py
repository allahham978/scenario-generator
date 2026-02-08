"""Transition Coverage — percentage of graph edges exercised across all scenarios."""

from __future__ import annotations

from typing import Any


def compute_transition_coverage(
    scenarios: list[dict[str, Any]],
    all_edges: set[tuple[str, str]],
) -> tuple[float, list[dict[str, str]]]:
    """Return (coverage_percent, uncovered_transitions).

    ``coverage_percent`` is in the range [0.0, 100.0].
    ``uncovered_transitions`` is a list of ``{"from": ..., "to": ...}`` dicts.
    """
    if not all_edges:
        return 100.0, []

    covered: set[tuple[str, str]] = set()
    for scenario in scenarios:
        for edge in scenario.get("_edges", []):
            covered.add(tuple(edge))

    uncovered = all_edges - covered
    coverage = len(covered) / len(all_edges) * 100.0

    uncovered_list = [
        {"from": src, "to": dst} for src, dst in sorted(uncovered)
    ]

    return coverage, uncovered_list
