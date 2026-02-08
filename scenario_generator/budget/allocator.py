"""Phase 1b — Hybrid Stratified Sampling / Budget Allocation.

Given covering paths and the requested ``num_scenarios``:
  * If budget <= covering paths: pick the top-N by edge coverage + length.
  * If budget >  covering paths: floor = all covering paths, then expand via
    (path x archetype) matrix to fill the remaining budget.

Guarantees at least one scenario per archetype when ``num_scenarios >= 5``.
"""

from __future__ import annotations

import itertools
import random
from typing import Any

from scenario_generator.schemas.base import Archetype, ARCHETYPES, PathAssignment


def allocate_budget(
    covering_paths: list[dict[str, Any]],
    num_scenarios: int,
    all_paths: list[dict[str, Any]] | None = None,
) -> list[PathAssignment]:
    """Return a list of ``PathAssignment`` objects ready for LLM generation."""
    archetype_list = list(Archetype)

    if num_scenarios <= 0:
        return []

    # --- Case 1: budget fits within the covering set ---
    if num_scenarios <= len(covering_paths):
        assignments: list[PathAssignment] = []
        for i, path in enumerate(covering_paths[:num_scenarios]):
            archetype = archetype_list[i % len(archetype_list)]
            assignments.append(PathAssignment(
                path=path["nodes"],
                edges=[tuple(e) for e in path["edges"]],
                archetype=archetype,
            ))
        return assignments

    # --- Case 2: budget exceeds covering set — expand ---
    assignments = []

    # Floor: every covering path gets one scenario.
    # Distribute archetypes round-robin to guarantee diversity in the floor.
    for i, path in enumerate(covering_paths):
        archetype = archetype_list[i % len(archetype_list)]
        assignments.append(PathAssignment(
            path=path["nodes"],
            edges=[tuple(e) for e in path["edges"]],
            archetype=archetype,
        ))

    remaining = num_scenarios - len(assignments)

    # Build the combinatorial matrix: (path, archetype) pairs not yet used.
    used_pairs: set[tuple[int, Archetype]] = {
        (i, a.archetype) for i, a in enumerate(assignments)
    }

    expansion_pool: list[PathAssignment] = []
    source_paths = all_paths if all_paths else covering_paths
    for path_idx, path in enumerate(source_paths):
        for archetype in archetype_list:
            if (path_idx, archetype) in used_pairs:
                continue
            expansion_pool.append(PathAssignment(
                path=path["nodes"],
                edges=[tuple(e) for e in path["edges"]],
                archetype=archetype,
            ))

    # Ensure archetype coverage: if any archetype is missing from the floor,
    # pull one matching entry from the expansion pool first.
    covered_archetypes = {a.archetype for a in assignments}
    missing = set(archetype_list) - covered_archetypes
    priority_picks: list[PathAssignment] = []

    for arch in missing:
        for candidate in expansion_pool:
            if candidate.archetype == arch:
                priority_picks.append(candidate)
                expansion_pool.remove(candidate)
                break

    # Fill remaining budget: priority picks first, then random from pool.
    random.shuffle(expansion_pool)
    filler = priority_picks + expansion_pool
    assignments.extend(filler[:remaining])

    return assignments
