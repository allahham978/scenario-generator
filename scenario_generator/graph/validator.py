"""Phase 0 — Pre-flight graph validation.

Checks performed before any LLM calls:
  * Missing transition targets  → hard error (abort)
  * Unreachable states          → warning
  * Dead-end states             → warning
  * Trapped SCCs                → warning
"""

from __future__ import annotations

from collections import deque
from typing import Any

import networkx as nx

from scenario_generator.schemas.base import ValidationReport


def _extract_states_and_edges(
    input_json: dict[str, Any],
) -> tuple[set[str], list[tuple[str, str]], str]:
    """Parse the raw input JSON into a state set, edge list, and initial state."""
    initial_state: str = input_json["initialState"]

    # Collect explicitly declared states (may be implicit via transitions).
    states: set[str] = set()
    if "states" in input_json:
        for s in input_json["states"]:
            name = s if isinstance(s, str) else s.get("name", s.get("id", ""))
            states.add(name)

    edges: list[tuple[str, str]] = []
    for t in input_json.get("transitions", []):
        src = t.get("from") or t.get("source", "")
        dst = t.get("to") or t.get("target", "")
        edges.append((src, dst))
        states.add(src)
        states.add(dst)

    states.add(initial_state)
    return states, edges, initial_state


def validate_graph(input_json: dict[str, Any]) -> ValidationReport:
    """Run all pre-flight checks and return a ``ValidationReport``."""
    report = ValidationReport()

    try:
        states, edges, initial_state = _extract_states_and_edges(input_json)
    except (KeyError, TypeError) as exc:
        report.errors.append(f"Failed to parse input graph: {exc}")
        return report

    if not states:
        report.errors.append("No states found in input JSON.")
        return report

    # --- Check: missing transition targets ---
    for src, dst in edges:
        if src not in states:
            report.errors.append(
                f"Transition references unknown source state: '{src}'"
            )
        if dst not in states:
            report.errors.append(
                f"Transition references unknown target state: '{dst}'"
            )

    if not report.is_valid:
        return report

    # Build a directed graph for further analysis.
    G = nx.DiGraph()
    G.add_nodes_from(states)
    G.add_edges_from(edges)

    # --- Check: unreachable states (BFS from initialState) ---
    reachable: set[str] = set()
    queue: deque[str] = deque([initial_state])
    while queue:
        node = queue.popleft()
        if node in reachable:
            continue
        reachable.add(node)
        for succ in G.successors(node):
            if succ not in reachable:
                queue.append(succ)

    unreachable = states - reachable
    if unreachable:
        report.warnings.append(
            f"Unreachable states (from '{initial_state}'): {sorted(unreachable)}"
        )

    # --- Check: dead-end states (no outbound transitions) ---
    dead_ends = [s for s in states if G.out_degree(s) == 0]
    if dead_ends:
        report.warnings.append(f"Dead-end states (no outbound): {sorted(dead_ends)}")

    # --- Check: trapped SCCs (strongly connected components with no exit) ---
    for scc in nx.strongly_connected_components(G):
        if len(scc) < 2:
            continue
        has_exit = any(
            succ not in scc for node in scc for succ in G.successors(node)
        )
        if not has_exit:
            report.warnings.append(
                f"Trapped cycle (no exit edge): {sorted(scc)}"
            )

    return report
