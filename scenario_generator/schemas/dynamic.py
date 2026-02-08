from __future__ import annotations

from typing import Any

from pydantic import create_model

from .base import BaseScenario, SchemaField

# Map the type strings from LLM schema discovery to Python types.
_TYPE_MAP: dict[str, type] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "array": list,
}


def build_dynamic_model(
    fields: list[SchemaField],
) -> type[BaseScenario]:
    """Create a Pydantic model at runtime with persona-specific fields.

    Each field discovered by the Schema Locker (Pass 1) becomes a required
    field on the model so that validation catches any missing keys.
    """
    field_definitions: dict[str, Any] = {}
    for f in fields:
        py_type = _TYPE_MAP.get(f.type, str)
        # (type, ...) means required with no default
        field_definitions[f.key] = (py_type, ...)

    return create_model(
        "DynamicScenario",
        __base__=BaseScenario,
        **field_definitions,
    )


def build_json_schema_for_openai(
    fields: list[SchemaField],
) -> dict[str, Any]:
    """Build the JSON Schema dict used for OpenAI Structured Outputs.

    This is passed as ``response_format.json_schema.schema`` so the model
    is forced to return exactly these fields.
    """
    properties: dict[str, Any] = {
        "scenarioName": {"type": "string"},
        "scenarioDescription": {"type": "string"},
        "criteria": {"type": "array", "items": {"type": "string"}},
    }
    required = ["scenarioName", "scenarioDescription", "criteria"]

    for f in fields:
        json_type = f.type if f.type in ("string", "number", "integer", "boolean") else "string"
        if f.type == "array":
            properties[f.key] = {
                "type": "array",
                "items": {"type": "string"},
                "description": f.description,
            }
        else:
            properties[f.key] = {
                "type": json_type,
                "description": f.description,
            }
        required.append(f.key)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
