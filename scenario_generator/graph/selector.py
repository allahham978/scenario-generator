"""Phase 1a (cont.) — Greedy max-coverage path selection.

Given a list of enumerated paths, select the minimum subset that covers
every edge in the graph at least once.  Paths are greedily picked by the
number of *new* (uncovered) edges they contribute.
"""

from __future__ import annotations

from typing import Any


def select_covering_paths(
    all_paths: list[dict[str, Any]],
    all_edges: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Return a minimal ordered list of paths that cover all graph edges.

    Uses a greedy set-cover heuristic:
      1. Sort by number of uncovered edges (desc).
      2. Pick the top path, mark its edges as covered.
      3. Repeat until all edges are covered (or paths exhausted).
    """
    uncovered: set[tuple[str, str]] = set(all_edges)
    selected: list[dict[str, Any]] = []
    remaining = list(all_paths)

    while uncovered and remaining:
        # Sort remaining paths by how many new edges they cover (desc),
        # breaking ties by total path length (prefer longer = more context).
        remaining.sort(
            key=lambda p: (
                len(set(map(tuple, p["edges"])) & uncovered),
                len(p["edges"]),
            ),
            reverse=True,
        )

        best = remaining.pop(0)
        best_edges = set(map(tuple, best["edges"]))

        if not (best_edges & uncovered):
            # No remaining path covers new edges — stop.
            break

        selected.append(best)
        uncovered -= best_edges

    return selected
