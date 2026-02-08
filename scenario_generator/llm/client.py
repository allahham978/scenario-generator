"""LLM Client — Protocol definition + Mock + OpenAI implementations.

The ``LLMClientProtocol`` defines the contract.  ``MockLLMClient`` fulfils
it deterministically for offline testing.  ``OpenAILLMClient`` is the real
implementation (requires OPENAI_API_KEY).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from abc import ABC, abstractmethod
from typing import Any

from scenario_generator.schemas.base import SchemaField


# ── Keyword → field catalogues used by the Mock to pick persona fields ──

_PERSONA_FIELD_CATALOG: dict[str, list[SchemaField]] = {
    # medical / clinic / health / insurance / appointment / patient
    "medical": [
        SchemaField(key="date_of_birth", type="string", description="Caller's date of birth for identity verification"),
        SchemaField(key="insurance_provider", type="string", description="Name of the caller's insurance company"),
        SchemaField(key="reason_for_visit", type="string", description="Brief description of why the caller needs an appointment"),
        SchemaField(key="preferred_date", type="string", description="Caller's preferred appointment date"),
        SchemaField(key="full_name", type="string", description="Caller's full legal name"),
    ],
    # food / burger / restaurant / drive / order / menu
    "food": [
        SchemaField(key="order_items", type="array", description="List of food items the caller wants to order"),
        SchemaField(key="special_requests", type="string", description="Any modifications or special requests for the order"),
        SchemaField(key="meal_size", type="string", description="Size of the meal: small, medium, or large"),
        SchemaField(key="payment_method", type="string", description="How the caller intends to pay"),
    ],
    # tech / support / IT / computer / software / device / troubleshoot
    "tech": [
        SchemaField(key="device_type", type="string", description="Type of device experiencing the issue"),
        SchemaField(key="issue_description", type="string", description="Description of the technical problem"),
        SchemaField(key="account_id", type="string", description="Caller's account or ticket ID"),
        SchemaField(key="operating_system", type="string", description="OS running on the affected device"),
    ],
    # hotel / reservation / booking / travel / room / stay
    "hotel": [
        SchemaField(key="check_in_date", type="string", description="Desired check-in date"),
        SchemaField(key="check_out_date", type="string", description="Desired check-out date"),
        SchemaField(key="num_guests", type="integer", description="Number of guests for the reservation"),
        SchemaField(key="room_preference", type="string", description="Preferred room type"),
        SchemaField(key="guest_name", type="string", description="Name for the reservation"),
    ],
}

_KEYWORD_TO_PERSONA: dict[str, str] = {
    "medical": "medical", "clinic": "medical", "health": "medical",
    "insurance": "medical", "appointment": "medical", "patient": "medical",
    "doctor": "medical", "receptionist": "medical",
    "burger": "food", "food": "food", "restaurant": "food",
    "drive": "food", "order": "food", "menu": "food",
    "pizza": "food", "coffee": "food",
    "tech": "tech", "support": "tech", "computer": "tech",
    "software": "tech", "device": "tech", "troubleshoot": "tech",
    "hotel": "hotel", "reservation": "hotel", "booking": "hotel",
    "travel": "hotel", "room": "hotel",
}

# Fallback fields when no persona matches.
_FALLBACK_FIELDS: list[SchemaField] = [
    SchemaField(key="caller_name", type="string", description="Full name of the caller"),
    SchemaField(key="caller_id", type="string", description="Unique identifier for the caller"),
    SchemaField(key="request_details", type="string", description="Details of the caller's primary request"),
]


# ── Mock data pools for realistic variation ──

_NAMES = [
    "Maria Garcia", "James Wilson", "Aisha Patel", "Kenji Tanaka",
    "Olga Petrov", "Carlos Mendez", "Fatima Al-Rashid", "David Kim",
    "Sarah O'Brien", "Wei Zhang", "Amara Okafor", "Lucas Bergström",
]

_DOB_POOL = [
    "03/15/1942", "1990-07-22", "11/28/1965", "2001-03-04",
    "06/30/1988", "1955-12-10", "09/17/1978", "2000-01-01",
    "04/22/1935", "1998-08-14", "07/03/1972", "1983-11-29",
]

_INSURANCE_POOL = [
    "Medicare", "BlueCross BlueShield", "Aetna", "UnitedHealthcare",
    "Cigna", "Kaiser Permanente", "Humana", "Anthem",
]

_VISIT_REASONS = [
    "Annual checkup", "Persistent headaches", "Follow-up on blood work",
    "Flu symptoms", "Back pain consultation", "Prescription renewal",
    "Skin rash evaluation", "Allergy testing",
]

_FOOD_ITEMS_POOL = [
    ["Classic Burger", "Large Fries", "Cola"],
    ["Veggie Burger", "Onion Rings", "Water"],
    ["BBQ Burger", "Coleslaw", "Milkshake"],
    ["Double Classic Burger", "Large Fries", "Sundae"],
    ["Veggie Burger", "Large Fries", "Iced Tea"],
    ["Classic Burger", "Onion Rings", "Pie", "Cola"],
]

_SPECIAL_REQUESTS = [
    "No pickles", "Extra cheese", "Gluten-free bun", "No onions",
    "Extra ketchup on the side", "Well-done patty", "No mayo",
    "Add jalapeños", "Light ice in the drink", "No salt on fries",
]

_DEVICE_TYPES = ["Laptop", "Desktop", "Smartphone", "Tablet", "Smart TV", "Router"]
_OS_POOL = ["Windows 11", "macOS 14", "Ubuntu 22.04", "iOS 17", "Android 14"]
_TECH_ISSUES = [
    "Screen freezes randomly during video calls",
    "Cannot connect to WiFi after update",
    "Application crashes on startup",
    "Battery drains unusually fast",
    "Printer not detected by the system",
    "Slow performance and high CPU usage",
]


def _detect_persona(system_prompt: str) -> str:
    """Detect persona from system prompt keywords."""
    lower = system_prompt.lower()
    for keyword, persona in _KEYWORD_TO_PERSONA.items():
        if keyword in lower:
            return persona
    return "generic"


# ── Protocol / ABC ──

class LLMClientProtocol(ABC):
    """Abstract interface that both Mock and OpenAI clients implement."""

    @abstractmethod
    async def discover_schema(
        self,
        system_prompt: str,
        state_names: list[str],
    ) -> list[SchemaField]:
        """Pass 1 (The Architect): identify persona-specific fields."""

    @abstractmethod
    async def generate_scenario(
        self,
        agent_prompt: str,
        path: list[str],
        edges: list[tuple[str, str]],
        archetype: str,
        archetype_description: str,
        locked_fields: list[SchemaField],
    ) -> dict[str, Any]:
        """Pass 2 (The Factory): generate one scenario for a given path."""


# ── Mock Implementation ──

class MockLLMClient(LLMClientProtocol):
    """Deterministic mock that simulates GPT-4o for offline testing.

    * ``discover_schema`` returns fields matched to the persona keywords.
    * ``generate_scenario`` returns a valid, fully-populated scenario dict
      with distinct data on every call (counter + rotating data pools).
    """

    def __init__(self) -> None:
        self._call_counter = 0

    async def discover_schema(
        self,
        system_prompt: str,
        state_names: list[str],
    ) -> list[SchemaField]:
        persona = _detect_persona(system_prompt)
        return list(_PERSONA_FIELD_CATALOG.get(persona, _FALLBACK_FIELDS))

    async def generate_scenario(
        self,
        agent_prompt: str,
        path: list[str],
        edges: list[tuple[str, str]],
        archetype: str,
        archetype_description: str,
        locked_fields: list[SchemaField],
    ) -> dict[str, Any]:
        self._call_counter += 1
        idx = self._call_counter

        persona = _detect_persona(agent_prompt)

        # Build the scenario name from the archetype + path endpoints.
        first_state = path[0] if path else "START"
        last_state = path[-1] if path else "END"
        scenario_name = (
            f"{archetype.replace('_', ' ').title()} "
            f"{first_state} to {last_state} #{idx}"
        )

        # Build description referencing the path.
        path_str = " → ".join(path)
        scenario_desc = self._build_description(
            archetype, archetype_description, path_str, idx
        )

        # Build criteria referencing specific states.
        criteria = self._build_criteria(path, edges, archetype, idx)

        # Build the dynamic fields.
        dynamic = self._build_dynamic_fields(persona, locked_fields, idx)

        result: dict[str, Any] = {
            "scenarioName": scenario_name,
            "scenarioDescription": scenario_desc,
            "criteria": criteria,
            **dynamic,
        }

        return result

    def _build_description(
        self,
        archetype: str,
        archetype_description: str,
        path_str: str,
        idx: int,
    ) -> str:
        openers = [
            "A caller contacts the agent",
            "The phone rings and a caller begins speaking",
            "An incoming call connects to the agent",
            "A customer reaches the agent by phone",
            "The line connects and a caller greets the agent",
            "A new caller is routed to the agent",
        ]
        opener = openers[idx % len(openers)]

        archetype_label = archetype.replace("_", "-")
        return (
            f"{opener} exhibiting {archetype_label} behavior. "
            f"{archetype_description} "
            f"The conversation traverses the following states: {path_str}. "
            f"[Mock scenario #{idx}]"
        )

    def _build_criteria(
        self,
        path: list[str],
        edges: list[tuple[str, str]],
        archetype: str,
        idx: int,
    ) -> list[str]:
        criteria: list[str] = []

        if edges:
            src, dst = edges[0]
            criteria.append(
                f"Agent transitions from {src} to {dst} after initial interaction"
            )

        if len(edges) > 1:
            src, dst = edges[-1]
            criteria.append(
                f"Agent reaches {dst} state by end of conversation"
            )

        if archetype == "hostile":
            criteria.append(
                "Agent remains professional and does not escalate tone"
            )
        elif archetype == "confused":
            criteria.append(
                "Agent re-prompts at least once when caller gives vague input"
            )
        elif archetype == "off_topic":
            criteria.append(
                "Agent successfully redirects caller back to the main task"
            )
        elif archetype == "mid_change":
            criteria.append(
                "Agent gracefully handles the change in caller's request"
            )
        else:
            criteria.append(
                "Agent completes the full workflow without errors"
            )

        if len(path) > 2:
            mid = path[len(path) // 2]
            criteria.append(f"Agent passes through {mid} during the flow")

        return criteria

    def _build_dynamic_fields(
        self,
        persona: str,
        locked_fields: list[SchemaField],
        idx: int,
    ) -> dict[str, Any]:
        """Populate each locked field with rotating realistic mock values."""
        values: dict[str, Any] = {}

        for field in locked_fields:
            values[field.key] = self._mock_value(field.key, field.type, idx)

        return values

    def _mock_value(self, key: str, field_type: str, idx: int) -> Any:
        """Return a realistic mock value based on the field name/type."""
        k = key.lower()

        # Name fields
        if "name" in k:
            return _NAMES[idx % len(_NAMES)]
        # DOB fields
        if "birth" in k or "dob" in k or k == "date_of_birth":
            return _DOB_POOL[idx % len(_DOB_POOL)]
        # Insurance
        if "insurance" in k:
            return _INSURANCE_POOL[idx % len(_INSURANCE_POOL)]
        # Visit / reason
        if "reason" in k or "visit" in k:
            return _VISIT_REASONS[idx % len(_VISIT_REASONS)]
        # Date fields
        if "date" in k:
            day = ((idx * 3) % 28) + 1
            return f"2025-03-{day:02d}"
        # Order items
        if "order" in k or "item" in k:
            return _FOOD_ITEMS_POOL[idx % len(_FOOD_ITEMS_POOL)]
        # Special requests
        if "special" in k or "request" in k or "modification" in k:
            return _SPECIAL_REQUESTS[idx % len(_SPECIAL_REQUESTS)]
        # Meal size
        if "size" in k or "meal" in k:
            return ["small", "medium", "large"][idx % 3]
        # Payment
        if "payment" in k:
            return ["cash", "credit card", "debit card", "mobile pay"][idx % 4]
        # Device
        if "device" in k:
            return _DEVICE_TYPES[idx % len(_DEVICE_TYPES)]
        # OS
        if "operating" in k or k == "os":
            return _OS_POOL[idx % len(_OS_POOL)]
        # Issue / problem
        if "issue" in k or "problem" in k:
            return _TECH_ISSUES[idx % len(_TECH_ISSUES)]
        # Account / ID fields
        if "account" in k or "id" in k:
            return f"ACCT-{10000 + idx}"
        # Guest count
        if "num" in k or "guest" in k or "count" in k:
            if field_type == "integer":
                return (idx % 4) + 1
            return str((idx % 4) + 1)
        # Room preference
        if "room" in k:
            return ["Standard Queen", "King Suite", "Double Twin", "Penthouse"][idx % 4]
        # Check-in / check-out
        if "check" in k:
            day = ((idx * 2) % 28) + 1
            return f"2025-04-{day:02d}"

        # Fallback by type
        if field_type == "integer":
            return idx
        if field_type == "number":
            return float(idx) + 0.5
        if field_type == "boolean":
            return idx % 2 == 0
        if field_type == "array":
            return [f"item_{idx}_a", f"item_{idx}_b"]

        # Default string
        return f"mock_{key}_{idx}"


# ── OpenAI Implementation (requires OPENAI_API_KEY) ──

class OpenAILLMClient(LLMClientProtocol):
    """Real OpenAI client using GPT-4o with Structured Outputs.

    Requires the ``OPENAI_API_KEY`` environment variable.
    """

    _MAX_RETRIES = 3

    def __init__(self, model: str = "gpt-4o") -> None:
        from dotenv import load_dotenv
        from openai import AsyncOpenAI

        load_dotenv()
        self.model = model
        self._client = AsyncOpenAI()

    async def _call(
        self,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.8,
    ) -> dict[str, Any]:
        """Low-level chat completion with retry."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "scenario_output",
                    "strict": True,
                    "schema": json_schema,
                },
            }
        else:
            kwargs["response_format"] = {"type": "json_object"}

        last_exc: Exception | None = None
        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                raw = resp.choices[0].message.content or "{}"
                return json.loads(raw)
            except Exception as exc:
                last_exc = exc
                if attempt < self._MAX_RETRIES:
                    await asyncio.sleep(2 ** attempt)

        raise RuntimeError(
            f"LLM call failed after {self._MAX_RETRIES} attempts: {last_exc}"
        )

    async def discover_schema(
        self,
        system_prompt: str,
        state_names: list[str],
    ) -> list[SchemaField]:
        from scenario_generator.llm.schema_locker import (
            SCHEMA_SYSTEM_PROMPT,
            build_schema_user_prompt,
            SCHEMA_RESPONSE_SCHEMA,
        )

        user_prompt = build_schema_user_prompt(system_prompt, state_names)
        result = await self._call(
            system_prompt=SCHEMA_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            json_schema=SCHEMA_RESPONSE_SCHEMA,
            temperature=0.3,
        )
        raw_fields = result.get("fields", [])
        return [
            SchemaField(key=f["key"], type=f["type"], description=f["description"])
            for f in raw_fields
            if all(k in f for k in ("key", "type", "description"))
        ]

    async def generate_scenario(
        self,
        agent_prompt: str,
        path: list[str],
        edges: list[tuple[str, str]],
        archetype: str,
        archetype_description: str,
        locked_fields: list[SchemaField],
    ) -> dict[str, Any]:
        from scenario_generator.llm.scenario_builder import (
            BUILDER_SYSTEM_PROMPT,
            build_scenario_user_prompt,
        )
        from scenario_generator.schemas.dynamic import build_json_schema_for_openai

        user_prompt = build_scenario_user_prompt(
            agent_prompt, path, edges, archetype,
            archetype_description, locked_fields,
        )
        json_schema = build_json_schema_for_openai(locked_fields)
        return await self._call(
            system_prompt=BUILDER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            json_schema=json_schema,
            temperature=0.8,
        )


# ── Factory ──

def get_client(mode: str = "mock", model: str = "gpt-4o") -> LLMClientProtocol:
    """Instantiate the appropriate client.

    Parameters
    ----------
    mode : str
        ``"mock"`` for offline testing, ``"openai"`` for real API calls.
    model : str
        Model name passed to the OpenAI client.
    """
    if mode == "openai":
        return OpenAILLMClient(model=model)
    return MockLLMClient()
