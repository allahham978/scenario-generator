"""Phase 1c — Schema Locking (Pass 1: The Architect).

``SchemaArchitect`` wraps the LLM client to discover persona-specific fields
and lock them for the rest of the pipeline.  Prompt constants are also
exported so that ``OpenAILLMClient`` can reuse them.
"""

from __future__ import annotations

from typing import Any

from scenario_generator.llm.client import LLMClientProtocol
from scenario_generator.schemas.base import SchemaField

# ── Prompt constants (shared with OpenAILLMClient) ──

SCHEMA_SYSTEM_PROMPT = (
    "You are a QA schema analyst. Given a Voice Agent's persona description, "
    "identify the 3-7 critical data fields that a realistic test scenario "
    "would need to include. Focus on fields the *caller* would provide or "
    "that the agent would collect during the conversation."
)

_USER_PROMPT_TEMPLATE = """\
Voice Agent persona and system prompt:

<agent_prompt>
{system_prompt}
</agent_prompt>

Additional context — the agent handles these states:
{state_names}

Return ONLY a JSON object with a single key "fields" containing an array of objects.
Each object must have exactly these keys:
- "key": the snake_case field name (e.g. "date_of_birth")
- "type": one of "string", "number", "integer", "boolean", "array"
- "description": a one-sentence description of the field

Example:
{{"fields": [{{"key": "date_of_birth", "type": "string", "description": "Caller's date of birth for identity verification"}}]}}
"""

SCHEMA_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "fields": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["string", "number", "integer", "boolean", "array"],
                    },
                    "description": {"type": "string"},
                },
                "required": ["key", "type", "description"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["fields"],
    "additionalProperties": False,
}


def build_schema_user_prompt(system_prompt: str, state_names: list[str]) -> str:
    """Render the user prompt for schema discovery (used by OpenAILLMClient)."""
    return _USER_PROMPT_TEMPLATE.format(
        system_prompt=system_prompt,
        state_names=", ".join(state_names),
    )


# ── SchemaArchitect class ──

class SchemaArchitect:
    """Pass 1 — Uses the LLM client to discover and lock schema fields.

    After calling ``discover()``, the locked fields are available via
    the ``.locked_fields`` property and can be injected into Pass 2.
    """

    def __init__(self, client: LLMClientProtocol) -> None:
        self._client = client
        self._locked_fields: list[SchemaField] | None = None

    @property
    def locked_fields(self) -> list[SchemaField]:
        if self._locked_fields is None:
            raise RuntimeError(
                "SchemaArchitect.discover() must be called before accessing locked_fields"
            )
        return self._locked_fields

    async def discover(
        self,
        agent_system_prompt: str,
        state_names: list[str],
    ) -> list[SchemaField]:
        """Call the LLM to discover persona-specific schema fields.

        Returns and caches the list of ``SchemaField`` objects.
        """
        self._locked_fields = await self._client.discover_schema(
            agent_system_prompt, state_names
        )
        return self._locked_fields
