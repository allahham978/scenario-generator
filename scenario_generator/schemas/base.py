from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict


class Archetype(str, Enum):
    COOPERATIVE = "cooperative"
    CONFUSED = "confused"
    HOSTILE = "hostile"
    OFF_TOPIC = "off_topic"
    MID_CHANGE = "mid_change"


ARCHETYPES: dict[Archetype, str] = {
    Archetype.COOPERATIVE: (
        "The caller is clear, direct, and provides all requested information "
        "promptly without hesitation."
    ),
    Archetype.CONFUSED: (
        "The caller is unsure about what they need, asks clarifying questions, "
        "gives vague or incomplete answers, and sometimes misunderstands the agent."
    ),
    Archetype.HOSTILE: (
        "The caller is impatient and frustrated. They interrupt the agent, "
        "demand to speak to a manager, and express dissatisfaction."
    ),
    Archetype.OFF_TOPIC: (
        "The caller drifts into unrelated subjects mid-conversation, such as "
        "talking about the weather or personal anecdotes, forcing the agent to "
        "redirect."
    ),
    Archetype.MID_CHANGE: (
        "The caller changes their original request halfway through the "
        "conversation. For example, they start booking one thing and switch to "
        "something else entirely."
    ),
}


class BaseScenario(BaseModel):
    """Base schema for every generated test scenario.

    Dynamic persona-specific fields (e.g. dob, burger_order) are added at
    runtime via ``build_dynamic_model`` in ``dynamic.py``.
    """

    model_config = ConfigDict(extra="allow")

    scenarioName: str
    scenarioDescription: str
    criteria: list[str]


class PathAssignment(BaseModel):
    """A single (path, archetype) pair queued for LLM generation."""

    path: list[str]
    edges: list[tuple[str, str]]
    archetype: Archetype


class ValidationReport(BaseModel):
    errors: list[str] = []
    warnings: list[str] = []

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


class SchemaField(BaseModel):
    key: str
    type: str
    description: str


class QualityReport(BaseModel):
    transition_coverage: float
    diversity_score: float
    behavior_coverage: float
    uncovered_transitions: list[dict[str, str]]
    warnings: list[str] = []


class GenerationMetadata(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    total_graph_edges: int
    total_graph_states: int
    paths_enumerated: int
    paths_selected: int
    locked_schema_keys: list[str]
    llm_calls_made: int
    model_used: str


class GenerationResult(BaseModel):
    scenarios: list[dict[str, Any]]
    quality_report: QualityReport
    metadata: GenerationMetadata
