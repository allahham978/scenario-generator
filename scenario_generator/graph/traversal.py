"""Phase 1a — DFS path enumeration with k=1 loop unrolling.

Rules:
  * Track visited nodes *in the current path* (not globally).
  * First revisit of a node: ALLOW (tests retry / loop logic).
  * Second revisit of the same node: TERMINATE this branch.
  * Max depth = 2 * |states| as a hard safety cap.
"""

from __future__ import annotations

from typing import Any

import networkx as nx


def _build_digraph(input_json: dict[str, Any]) -> tuple[nx.DiGraph, str]:
    """Build a NetworkX DiGraph from the raw input JSON."""
    initial_state: str = input_json["initialState"]

    G = nx.DiGraph()

    # Add nodes from explicit states list (if present).
    for s in input_json.get("states", []):
        name = s if isinstance(s, str) else s.get("name", s.get("id", ""))
        G.add_node(name)

    # Add edges from transitions.
    for t in input_json.get("transitions", []):
        src = t.get("from") or t.get("source", "")
        dst = t.get("to") or t.get("target", "")
        G.add_edge(src, dst, **t)

    G.add_node(initial_state)
    return G, initial_state


def enumerate_paths(
    input_json: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return all distinct paths through the state graph.

    Each path is a dict with:
      - ``nodes``: ordered list of state names
      - ``edges``: list of (src, dst) tuples traversed
    """
    G, initial_state = _build_digraph(input_json)
    max_depth = 2 * G.number_of_nodes()
    all_paths: list[dict[str, Any]] = []

    def _dfs(
        node: str,
        path_nodes: list[str],
        path_edges: list[tuple[str, str]],
        visit_counts: dict[str, int],
    ) -> None:
        successors = list(G.successors(node))

        # Leaf node (dead-end) — record path.
        if not successors:
            all_paths.append({
                "nodes": list(path_nodes),
                "edges": list(path_edges),
            })
            return

        if len(path_nodes) >= max_depth:
            # Safety cap reached — record partial path.
            all_paths.append({
                "nodes": list(path_nodes),
                "edges": list(path_edges),
            })
            return

        expanded = False
        for succ in successors:
            succ_visits = visit_counts.get(succ, 0)
            if succ_visits >= 2:
                # Already revisited once in this path — skip.
                continue

            expanded = True
            path_nodes.append(succ)
            path_edges.append((node, succ))
            visit_counts[succ] = succ_visits + 1

            _dfs(succ, path_nodes, path_edges, visit_counts)

            path_nodes.pop()
            path_edges.pop()
            visit_counts[succ] = succ_visits

        if not expanded:
            # All successors blocked by visit cap — record path.
            all_paths.append({
                "nodes": list(path_nodes),
                "edges": list(path_edges),
            })

    _dfs(
        node=initial_state,
        path_nodes=[initial_state],
        path_edges=[],
        visit_counts={initial_state: 1},
    )

    return all_paths
