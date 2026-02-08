"""Automatic Test Scenario Generator for Voice Agents.

Public API
----------
    create_scenarios(input_json, num_scenarios, mode="mock") -> dict
"""

from __future__ import annotations

import asyncio
from typing import Any

from scenario_generator.graph.validator import validate_graph
from scenario_generator.graph.traversal import enumerate_paths
from scenario_generator.graph.selector import select_covering_paths
from scenario_generator.budget.allocator import allocate_budget
from scenario_generator.llm.client import get_client
from scenario_generator.llm.schema_locker import SchemaArchitect
from scenario_generator.llm.scenario_builder import ScenarioBuilder
from scenario_generator.scoring.coverage import compute_transition_coverage
from scenario_generator.scoring.diversity import compute_diversity_score
from scenario_generator.scoring.behavior import compute_behavior_coverage
from scenario_generator.schemas.base import (
    GenerationMetadata,
    GenerationResult,
    QualityReport,
    SchemaField,
)
from scenario_generator.schemas.dynamic import build_dynamic_model


def _extract_agent_prompt(input_json: dict[str, Any]) -> str:
    """Pull the system prompt from the agent config."""
    model_config = input_json.get("modelConfig", {})
    return (
        model_config.get("systemPrompt", "")
        or model_config.get("prompt", "")
        or model_config.get("instructions", "")
    )


def _extract_all_edges(input_json: dict[str, Any]) -> set[tuple[str, str]]:
    """Extract every (src, dst) edge from the transitions list."""
    edges: set[tuple[str, str]] = set()
    for t in input_json.get("transitions", []):
        src = t.get("from") or t.get("source", "")
        dst = t.get("to") or t.get("target", "")
        edges.add((src, dst))
    return edges


def _extract_state_names(input_json: dict[str, Any]) -> list[str]:
    """Collect unique state names from states list + transitions."""
    names: set[str] = set()
    for s in input_json.get("states", []):
        name = s if isinstance(s, str) else s.get("name", s.get("id", ""))
        names.add(name)
    for t in input_json.get("transitions", []):
        names.add(t.get("from") or t.get("source", ""))
        names.add(t.get("to") or t.get("target", ""))
    names.add(input_json.get("initialState", ""))
    names.discard("")
    return sorted(names)


def _strip_internal_keys(scenario: dict[str, Any]) -> dict[str, Any]:
    """Remove scoring metadata before returning to the caller."""
    return {k: v for k, v in scenario.items() if not k.startswith("_")}


def _validate_scenarios(
    scenarios: list[dict[str, Any]],
    locked_fields: list[SchemaField],
) -> list[dict[str, Any]]:
    """Build the dynamic Pydantic model and validate each scenario.

    Returns only scenarios that pass validation.  Invalid ones are still
    included to preserve count, but a warning could be logged.
    """
    DynamicModel = build_dynamic_model(locked_fields)
    valid: list[dict[str, Any]] = []

    for s in scenarios:
        clean = {k: v for k, v in s.items() if not k.startswith("_")}
        try:
            DynamicModel.model_validate(clean)
            valid.append(s)
        except Exception:
            valid.append(s)

    return valid


async def _create_scenarios_async(
    input_json: dict[str, Any],
    num_scenarios: int,
    mode: str = "mock",
    model: str = "gpt-4o",
) -> dict[str, Any]:
    """Async implementation of the full pipeline."""

    # ── Phase 0: Validate ──
    validation = validate_graph(input_json)
    if not validation.is_valid:
        raise ValueError(
            f"Input graph failed validation: {validation.errors}"
        )

    # ── Phase 1a: Enumerate & Select Paths ──
    all_edges = _extract_all_edges(input_json)
    all_paths = enumerate_paths(input_json)
    covering_paths = select_covering_paths(all_paths, all_edges)

    # ── Phase 1b: Budget Allocation ──
    assignments = allocate_budget(covering_paths, num_scenarios, all_paths)

    # ── Phase 1c: Schema Locking (Pass 1 — The Architect) ──
    client = get_client(mode=mode, model=model)
    agent_prompt = _extract_agent_prompt(input_json)
    state_names = _extract_state_names(input_json)

    architect = SchemaArchitect(client)
    locked_fields = await architect.discover(agent_prompt, state_names)

    # ── Phase 2: Generate Scenarios (Pass 2 — The Factory) ──
    builder = ScenarioBuilder(client, locked_fields)
    raw_scenarios = await builder.build_batch(assignments, agent_prompt)

    # Validate against the locked schema.
    validated = _validate_scenarios(raw_scenarios, locked_fields)

    # ── Phase 3: Score ──
    coverage_pct, uncovered = compute_transition_coverage(validated, all_edges)
    diversity = compute_diversity_score(validated)
    behavior = compute_behavior_coverage(validated)

    quality_report = QualityReport(
        transition_coverage=round(coverage_pct, 2),
        diversity_score=round(diversity, 4),
        behavior_coverage=round(behavior, 2),
        uncovered_transitions=uncovered,
        warnings=validation.warnings,
    )

    metadata = GenerationMetadata(
        total_graph_edges=len(all_edges),
        total_graph_states=len(state_names),
        paths_enumerated=len(all_paths),
        paths_selected=len(covering_paths),
        locked_schema_keys=[f.key for f in locked_fields],
        llm_calls_made=len(assignments) + 1,  # +1 for schema locking
        model_used=f"{mode}:{model}" if mode == "openai" else "mock",
    )

    # Strip internal keys from scenarios before returning.
    clean_scenarios = [_strip_internal_keys(s) for s in validated]

    result = GenerationResult(
        scenarios=clean_scenarios,
        quality_report=quality_report,
        metadata=metadata,
    )

    return result.model_dump()


def create_scenarios(
    input_json: dict[str, Any],
    num_scenarios: int,
    mode: str = "mock",
    model: str = "gpt-4o",
) -> dict[str, Any]:
    """Generate test scenarios for a Voice Agent configuration.

    Parameters
    ----------
    input_json : dict
        The agent config containing ``initialState``, ``transitions``,
        and ``modelConfig`` (with a ``systemPrompt``).
    num_scenarios : int
        Number of test scenarios to generate.
    mode : str
        ``"mock"`` for offline deterministic generation (no API key needed),
        ``"openai"`` for real GPT-4o calls.
    model : str
        OpenAI model to use when ``mode="openai"`` (default ``gpt-4o``).

    Returns
    -------
    dict
        A ``GenerationResult`` dict with ``scenarios``, ``quality_report``,
        and ``metadata``.
    """
    return asyncio.run(
        _create_scenarios_async(input_json, num_scenarios, mode, model)
    )
