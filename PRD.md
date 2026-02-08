# PRD: Automatic Test Scenario Generator for Voice Agents

## 1. Overview

**Function Signature:** `create_scenarios(input_json: dict, num_scenarios: int) -> list[dict]`

Build a system that takes a Voice Agent's configuration (states, prompts, transitions) and produces diverse, high-quality test scenarios with **mathematical coverage guarantees** — not probabilistic hopes.

**Core Differentiator:** A hybrid architecture where graph algorithms guarantee structural coverage and the LLM is constrained to humanizing pre-computed paths — not inventing them.

---

## 2. Architecture: The Three-Phase Pipeline

```
input_json
    │
    ▼
┌──────────────────────┐
│  PHASE 0: Validate   │  Graph validation (pre-flight)
│  - Unreachable nodes  │
│  - Dead-end states    │
│  - Malformed edges    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  PHASE 1: Analyze    │  Pure algorithms, zero LLM cost
│  - DFS path enum     │
│  - Path selection    │
│  - Budget allocation │
│  - Schema locking    │  (1 LLM call)
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  PHASE 2: Generate   │  LLM humanizes each path
│  - Per-path prompts  │
│  - Structured output │
│  - Behavioral inject │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  PHASE 3: Score      │  Passive quality report
│  - Coverage %        │
│  - Diversity score   │
│  - Behavior coverage │
└──────────────────────┘
```

---

## 3. Phase 0: Pre-Flight Graph Validation

Before any generation, validate the input state graph:

| Check                  | Method                          | Result          |
|------------------------|---------------------------------|-----------------|
| Unreachable states     | BFS from `initialState`         | Warning + list  |
| Dead-end states (no outbound) | Out-degree check         | Warning + list  |
| Missing transition targets | Edge target ∈ state set     | Error (abort)   |
| Infinite cycles (no exit) | Detect SCCs with no outbound edge to rest of graph | Warning |

**Return type:** `ValidationReport` with `errors: list[str]`, `warnings: list[str]`, `is_valid: bool`.
Generation proceeds only if `is_valid == True` (no hard errors). Warnings are passed through to the final output.

---

## 4. Phase 1a: Graph Traversal — DFS with k=1 Loop Unrolling

### Algorithm

```
enumerate_paths(graph, initial_state, max_depth=2*|states|):
    DFS from initial_state
    Track visited nodes IN THE CURRENT PATH (not globally)
    On revisiting a node already in the current path:
        - First revisit: ALLOW (tests retry/loop logic)
        - Second revisit: TERMINATE this path (prevents infinite recursion)
    Collect all root-to-leaf and root-to-terminated paths
```

### Path Selection (Greedy Max-Coverage)

After enumeration, select paths that maximize **edge coverage**:

```
selected_paths = []
uncovered_edges = set(all_edges)
sorted_paths = sort(paths, key=lambda p: |p.edges ∩ uncovered_edges|, desc)

for path in sorted_paths:
    if not uncovered_edges:
        break
    selected_paths.append(path)
    uncovered_edges -= path.edges
```

This gives us the **minimum covering set** — the floor of guaranteed paths.

---

## 5. Phase 1b: Budget Allocation — Hybrid Stratified Sampling

Given `num_scenarios` and `num_covering_paths`:

```
if num_scenarios <= num_covering_paths:
    # Prioritize: select top-N paths by edge coverage + length diversity
    scenarios = select_top_n(covering_paths, num_scenarios)

elif num_scenarios > num_covering_paths:
    # Floor: all covering paths get a scenario
    # Expansion: remaining budget filled via (path × archetype) matrix
    floor_scenarios = covering_paths
    remaining = num_scenarios - len(floor_scenarios)
    expansion = sample_from_matrix(covering_paths × archetypes, remaining)
    scenarios = floor_scenarios + expansion
```

### Behavioral Archetype Taxonomy

| Archetype      | Modifier Injected into LLM Prompt                                |
|----------------|------------------------------------------------------------------|
| `cooperative`  | Caller is clear, direct, provides all info promptly              |
| `confused`     | Caller is unsure, asks clarifying questions, gives vague answers |
| `hostile`      | Caller is impatient, interrupts, demands escalation              |
| `off_topic`    | Caller drifts into unrelated subjects mid-conversation           |
| `mid_change`   | Caller changes their original request halfway through            |

**Minimum guarantee:** At least one scenario per archetype (when `num_scenarios >= 5`).

---

## 6. Phase 1c: Schema Locking — Two-Pass LLM Strategy

### Pass 1: The Architect (1 LLM call)

**Prompt:**
```
Given this Voice Agent persona and prompt:
<agent_prompt>{modelConfig.systemPrompt}</agent_prompt>

Identify the 3-7 critical data fields that a test scenario for this
agent would need. Return ONLY a JSON array of objects:
[{"key": "field_name", "type": "string|number|boolean|array", "description": "..."}]
```

**Output:** Locked schema keys (e.g., `["dob", "insurance_provider", "preferred_date"]` for medical).

### Pass 2: The Factory (N LLM calls)

The locked keys are injected into every scenario generation prompt, ensuring schema consistency across all scenarios.

### Pydantic Implementation

```python
class BaseScenario(BaseModel):
    model_config = ConfigDict(extra="allow")

    scenarioName: str
    scenarioDescription: str
    criteria: list[str]

# At runtime, after Pass 1:
DynamicScenario = create_model(
    "DynamicScenario",
    __base__=BaseScenario,
    dob=(str, ...),
    insurance_provider=(str, ...),
    preferred_date=(str, ...),
)
```

**Post-validation:** Any scenario missing a locked key is flagged as a generation failure.

---

## 7. Phase 2: LLM Generation — Per-Path Prompting

### Prompt Template (OpenAI GPT-4o, Structured Outputs)

Each scenario gets its own LLM call with:

```
You are generating a test scenario for a Voice Agent.

<persona>
{modelConfig.systemPrompt}
</persona>

<state_path>
{path: [STATE_A → STATE_B → STATE_C]}
Transitions: [
  {from: STATE_A, to: STATE_B, trigger: "user provides name"},
  {from: STATE_B, to: STATE_C, trigger: "user confirms appointment"}
]
</state_path>

<behavior>
Caller archetype: {archetype}
{archetype_description}
</behavior>

<required_fields>
{locked_schema_keys}
</required_fields>

Generate a single test scenario that:
1. Follows EXACTLY the state path above
2. Embodies the caller archetype behavior
3. Includes realistic values for all required fields
4. Has 2-4 natural-language criteria that reference specific states

Return JSON matching the provided schema.
```

**LLM Config:**
- Model: `gpt-4o`
- `response_format: { "type": "json_schema", "json_schema": { ... } }`
- Temperature: `0.8` (enough variety in humanization, path is already fixed)

---

## 8. Phase 3: Passive Quality Scoring

### Metric 1: Transition Coverage (%)

```
covered_edges = union(scenario.path.edges for scenario in scenarios)
transition_coverage = len(covered_edges) / len(all_graph_edges) * 100
```

**Target:** 100% when `num_scenarios >= num_covering_paths`.

### Metric 2: Diversity Score (Jaccard Distance)

```
For each pair of scenarios (i, j):
    tokens_i = tokenize(scenario_i.scenarioDescription)
    tokens_j = tokenize(scenario_j.scenarioDescription)
    jaccard_distance = 1 - |tokens_i ∩ tokens_j| / |tokens_i ∪ tokens_j|

diversity_score = mean(all_pairwise_jaccard_distances)
```

**Range:** 0.0 (identical) to 1.0 (perfectly diverse).
**Healthy threshold:** > 0.6 (advisory, not enforced).

### Metric 3: Behavior Coverage (%)

```
represented_archetypes = set(scenario.archetype for scenario in scenarios)
behavior_coverage = len(represented_archetypes) / len(ALL_ARCHETYPES) * 100
```

### Quality Report Schema

```python
class QualityReport(BaseModel):
    transition_coverage: float      # 0.0 - 100.0
    diversity_score: float          # 0.0 - 1.0
    behavior_coverage: float        # 0.0 - 100.0
    uncovered_transitions: list[dict]  # [{from, to}] edges not hit
    warnings: list[str]             # from pre-flight validation
```

---

## 9. Output Schema

### Final Return Structure

```python
class GenerationResult(BaseModel):
    scenarios: list[DynamicScenario]   # The generated test cases
    quality_report: QualityReport      # Passive scoring
    metadata: GenerationMetadata       # Debug/audit info

class GenerationMetadata(BaseModel):
    total_graph_edges: int
    total_graph_states: int
    paths_enumerated: int
    paths_selected: int
    locked_schema_keys: list[str]
    llm_calls_made: int
    model_used: str
```

### Individual Scenario Example (Medical Receptionist)

```json
{
  "scenarioName": "Confused Elderly Patient Scheduling",
  "scenarioDescription": "An elderly caller is unsure about their insurance details and struggles to provide their date of birth correctly on the first attempt. They eventually provide the correct information after the agent patiently re-asks.",
  "criteria": [
    "Agent transitions from GREETING to COLLECT_INFO after identifying caller intent",
    "Agent handles incorrect DOB input gracefully and re-prompts",
    "Agent reaches SCHEDULING state after all info is collected",
    "Agent confirms appointment details before ending call"
  ],
  "dob": "03/15/1942",
  "insurance_provider": "Medicare",
  "preferred_date": "next Tuesday"
}
```

---

## 10. Project Structure

```
scenario_generator/
├── __init__.py              # Exports create_scenarios()
├── cli.py                   # Typer CLI entry point
├── graph/
│   ├── __init__.py
│   ├── validator.py         # Phase 0: Pre-flight checks
│   ├── traversal.py         # DFS + k=1 loop unrolling
│   └── selector.py          # Greedy max-coverage path selection
├── llm/
│   ├── __init__.py
│   ├── client.py            # OpenAI client wrapper
│   ├── schema_locker.py     # Pass 1: Architect (field discovery)
│   └── scenario_builder.py  # Pass 2: Factory (per-path generation)
├── scoring/
│   ├── __init__.py
│   ├── coverage.py          # Transition coverage calculation
│   ├── diversity.py         # Jaccard distance computation
│   └── behavior.py          # Archetype coverage check
├── schemas/
│   ├── __init__.py
│   ├── base.py              # BaseScenario, QualityReport, etc.
│   └── dynamic.py           # Runtime Pydantic model creation
└── budget/
    ├── __init__.py
    └── allocator.py          # Stratified sampling logic
```

---

## 11. Dependency Stack

| Package        | Purpose                                    |
|----------------|--------------------------------------------|
| `openai`       | GPT-4o API client + Structured Outputs     |
| `pydantic`     | Schema validation + dynamic model creation |
| `typer`        | CLI interface                              |
| `networkx`     | Graph operations (DFS, SCC detection)      |
| `rich`         | CLI output formatting                      |

---

## 12. Key Design Principles

1. **LLM is a humanizer, not an architect.** The algorithm decides WHAT to test; the LLM decides HOW to describe it.
2. **Schema Locking prevents drift.** Two-pass generation ensures all scenarios share the same fields.
3. **Coverage is mathematical, not aspirational.** Greedy edge-coverage selection guarantees we don't miss transitions.
4. **Quality is measured, not assumed.** Three orthogonal metrics give a complete picture.
5. **Archetypes prevent monoculture.** The behavioral matrix ensures we don't get 10 polite callers.

---

## 13. Risk Register

| Risk                          | Mitigation                                           |
|-------------------------------|------------------------------------------------------|
| LLM ignores state path        | Structured Output schema enforces path reference; post-validate criteria mention target states |
| Schema Lock picks wrong fields | Prompt explicitly scoped to persona; human can override via optional `schema_hints` param |
| Jaccard too coarse for diversity | Acceptable: structural diversity is guaranteed by graph; Jaccard is a glitch detector only |
| GPT-4o rate limits            | Batch calls with asyncio; respect rate limits with exponential backoff |
| Graph has 100+ paths          | Greedy selector caps at covering set; budget allocator prevents explosion |

---

## 14. Success Criteria

The system is "done" when:

- [ ] `create_scenarios()` accepts any valid agent config and returns valid JSON
- [ ] Transition coverage = 100% when `num_scenarios >= covering_set_size`
- [ ] Diversity score > 0.6 on average across test runs
- [ ] All 5 behavioral archetypes appear when `num_scenarios >= 5`
- [ ] Schema consistency: 0 missing locked keys across all scenarios
- [ ] Pre-flight validation catches malformed graphs before wasting LLM calls
- [ ] CLI works: `python -m scenario_generator generate --input config.json --n 10`
