"""Phase 2 — Per-path scenario generation (Pass 2: The Factory).

``ScenarioBuilder`` takes locked schema fields and a list of path
assignments, then calls the LLM client for each one concurrently.
Prompt constants are exported for ``OpenAILLMClient`` reuse.
"""

from __future__ import annotations

import asyncio
from typing import Any

from scenario_generator.llm.client import LLMClientProtocol
from scenario_generator.schemas.base import (
    ARCHETYPES,
    PathAssignment,
    SchemaField,
)

# ── Prompt constants (shared with OpenAILLMClient) ──

BUILDER_SYSTEM_PROMPT = (
    "You are a test-scenario writer for Voice Agent QA. You generate "
    "realistic, detailed test scenarios that a human tester could execute "
    "against a Voice Agent. Each scenario must faithfully follow the "
    "provided state path and embody the specified caller archetype."
)

_USER_PROMPT_TEMPLATE = """\
Generate a single test scenario for the following Voice Agent.

<persona>
{agent_prompt}
</persona>

<state_path>
Path: {path_display}
Transitions:
{transitions_display}
</state_path>

<behavior>
Caller archetype: {archetype}
{archetype_description}
</behavior>

<required_fields>
The scenario JSON MUST include these persona-specific fields with realistic values:
{fields_display}
</required_fields>

Requirements:
1. Follow EXACTLY the state path above — the scenario description must naturally walk through each transition in order.
2. Embody the "{archetype}" caller archetype throughout the scenario.
3. Include realistic, varied values for ALL required fields listed above.
4. Write 2-4 natural-language criteria that reference specific states from the path (e.g., "Agent transitions from X to Y when ...").
5. The scenarioName should be concise and descriptive (max 8 words).

Return a single JSON object matching the provided schema.
"""


def _format_path(path: list[str]) -> str:
    return " → ".join(path)


def _format_transitions(edges: list[tuple[str, str]]) -> str:
    lines = [f"  {src} → {dst}" for src, dst in edges]
    return "\n".join(lines) if lines else "  (single state, no transitions)"


def _format_fields(fields: list[SchemaField]) -> str:
    return "\n".join(f"  - {f.key} ({f.type}): {f.description}" for f in fields)


def build_scenario_user_prompt(
    agent_prompt: str,
    path: list[str],
    edges: list[tuple[str, str]],
    archetype: str,
    archetype_description: str,
    locked_fields: list[SchemaField],
) -> str:
    """Render the user prompt for scenario generation (used by OpenAILLMClient)."""
    return _USER_PROMPT_TEMPLATE.format(
        agent_prompt=agent_prompt,
        path_display=_format_path(path),
        transitions_display=_format_transitions(edges),
        archetype=archetype,
        archetype_description=archetype_description,
        fields_display=_format_fields(locked_fields),
    )


# ── ScenarioBuilder class ──

class ScenarioBuilder:
    """Pass 2 — Uses the LLM client to generate one scenario per assignment.

    Each ``PathAssignment`` gets its own LLM call.  Calls run concurrently.
    Internal metadata (``_archetype``, ``_edges``) is injected into each
    result for downstream quality scoring.
    """

    def __init__(
        self,
        client: LLMClientProtocol,
        locked_fields: list[SchemaField],
    ) -> None:
        self._client = client
        self._locked_fields = locked_fields

    async def build_one(
        self,
        assignment: PathAssignment,
        agent_prompt: str,
    ) -> dict[str, Any]:
        """Generate a single scenario and inject scoring metadata."""
        result = await self._client.generate_scenario(
            agent_prompt=agent_prompt,
            path=assignment.path,
            edges=assignment.edges,
            archetype=assignment.archetype.value,
            archetype_description=ARCHETYPES[assignment.archetype],
            locked_fields=self._locked_fields,
        )

        # Inject internal metadata for downstream scoring.
        result["_archetype"] = assignment.archetype.value
        result["_edges"] = [list(e) for e in assignment.edges]

        return result

    async def build_batch(
        self,
        assignments: list[PathAssignment],
        agent_prompt: str,
    ) -> list[dict[str, Any]]:
        """Generate all scenarios concurrently.

        Returns a list of raw dicts in the same order as *assignments*.
        """
        tasks = [
            self.build_one(a, agent_prompt) for a in assignments
        ]
        return list(await asyncio.gather(*tasks))
