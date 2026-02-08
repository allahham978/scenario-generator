"""Behavior Coverage — percentage of the archetype taxonomy represented."""

from __future__ import annotations

from typing import Any

from scenario_generator.schemas.base import Archetype


def compute_behavior_coverage(scenarios: list[dict[str, Any]]) -> float:
    """Return the percentage of archetypes represented across all scenarios.

    Range: 0.0 to 100.0.
    """
    all_archetypes = set(Archetype)
    if not all_archetypes:
        return 100.0

    represented: set[str] = set()
    for s in scenarios:
        arch = s.get("_archetype")
        if arch:
            represented.add(arch)

    return len(represented) / len(all_archetypes) * 100.0
