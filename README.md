# Voice Agent Scenario Generator

**A hybrid graph-LLM engine that generates mathematically covering test suites for Voice AI.**

---

## The Problem

Most LLM-based test generators treat scenario creation as a text generation task: feed a prompt, hope for the best, manually check quality. This fails at scale because there is no structural guarantee that the generated scenarios actually cover the system under test.

This project treats it as what it actually is: a **graph coverage problem with a natural-language rendering layer**.

| | Naive LLM Generation | This Architecture |
|---|---|---|
| **Coverage** | Probabilistic — hopes the LLM explores all paths | **Deterministic** — DFS enumerates all paths, greedy set-cover selects the minimum covering set |
| **Schema Consistency** | Schema drift across scenarios (`dob` vs `birth_date` vs `date_of_birth`) | **Schema Locking** — two-pass LLM discovers fields once, enforces them everywhere |
| **Edge Cases** | Over-indexes on happy paths | **Behavioral Matrix** — enforces cooperative, confused, hostile, off-topic, and mid-change archetypes |
| **Cost Control** | One mega-prompt, unpredictable token usage | **Minimized calls** — greedy set-cover reduces to 3 paths for a 12-edge graph |
| **Testability** | Requires live API key to run anything | **MockLLMClient** — full pipeline runs offline at $0 |
| **Quality Metric** | "Looks good to me" | **Three scored dimensions** — transition coverage %, Jaccard diversity, behavior coverage % |

---

## Key Engineering Decisions

### 1. Hybrid Architecture: Algorithm Decides *What*, LLM Decides *How*

The core insight is **separation of concerns**. A state-transition graph is a discrete structure — the set of valid paths through it is finite and enumerable. Using an LLM to *discover* paths is wasteful and unreliable. Instead:

- **DFS with k=1 Loop Unrolling** enumerates all valid paths through the agent's state graph. Cycles (e.g., retry loops) are allowed once per node per path, then terminated — modeling a "caller patience limit" rather than an arbitrary depth cap.
- **Greedy Set-Cover** selects the minimum subset of paths that covers every edge at least once. A 12-edge medical receptionist graph requires only **3 paths** for 100% coverage.
- **The LLM** receives a single pre-computed path and "humanizes" it into a realistic test scenario. It cannot hallucinate transitions that don't exist in the graph.

### 2. Schema Locking: Two-Pass Generation

Dynamic personas (medical receptionist, drive-through, tech support) require different output fields (`insurance_provider` vs `order_items`). Hardcoding schemas defeats the purpose. Letting the LLM freestyle causes **schema drift**.

The solution is a **two-pass strategy**:

1. **Pass 1 — The Architect** (1 LLM call): Analyzes the agent's system prompt and returns 3-7 persona-specific field definitions. These become the **locked schema**.
2. **Pass 2 — The Factory** (N LLM calls): Each scenario generation call receives the locked fields as a constraint. **Pydantic `create_model()`** builds a runtime-validated model ensuring every scenario conforms.

### 3. Cost Optimization: Greedy Set-Cover

Rather than generating one scenario per graph path (which explodes combinatorially with cycles), the **greedy set-cover algorithm** finds the minimum set of paths covering all edges. Remaining budget is filled via a **(path x archetype) combinatorial matrix** — reusing paths with different behavioral modifiers rather than discovering new paths.

For the medical receptionist example: 10 paths enumerated → **3 covering paths** → 10 scenarios generated with 5 distinct archetypes.

### 4. Operational Maturity: MockLLMClient

The `MockLLMClient` is not a stub that returns `{"mock": true}`. It is a **deterministic simulation** that:

- Detects the persona from system prompt keywords and returns matching field catalogs
- Generates structurally valid scenarios with rotating data pools (12 names, 12 DOBs, 8 insurers, etc.)
- Produces distinct output per call via an internal counter
- Enables full integration testing of the Graph → Budget → Schema → Generation → Scoring pipeline at **zero cost**

---

## Quick Start

```bash
# Install
pip install -e .

# Run the full pipeline (no API key needed)
python -m scenario_generator generate \
  --input examples/medical_receptionist.json \
  --n 10 \
  --mode mock

# Save output to file
python -m scenario_generator generate \
  --input examples/medical_receptionist.json \
  --n 10 \
  --mode mock \
  --output results.json

# Run with real OpenAI API
export OPENAI_API_KEY=sk-...
python -m scenario_generator generate \
  --input examples/medical_receptionist.json \
  --n 10 \
  --mode openai
```

**Output (Medical Receptionist, 10 scenarios):**

```
┏━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ Metric                ┃ Value  ┃
┡━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ Transition Coverage   │ 100.0% │
│ Diversity Score       │ 0.517  │
│ Behavior Coverage     │ 100.0% │
│ Uncovered Transitions │ 0      │
└───────────────────────┴────────┘
States: 8 | Edges: 12 | Paths enumerated: 10 | Paths selected: 3 | LLM calls: 11
Schema keys: [date_of_birth, insurance_provider, reason_for_visit, preferred_date, full_name]
```

**Offline utilities (zero LLM calls):**

```bash
# Validate a graph for errors before spending on API calls
python -m scenario_generator validate --input config.json

# Inspect all enumerated paths and the minimum covering set
python -m scenario_generator paths --input config.json
```

---

## Architecture

```mermaid
flowchart TB
    Input["Input JSON<br/><i>states, transitions, prompt</i>"]

    subgraph "Phase 0 — Validate"
        V["Graph Validator<br/><code>graph/validator.py</code>"]
    end

    subgraph "Phase 1 — Analyze"
        DFS["Path Enumerator<br/><code>graph/traversal.py</code><br/><i>DFS + k=1 loop unrolling</i>"]
        SEL["Path Selector<br/><code>graph/selector.py</code><br/><i>Greedy set-cover</i>"]
        BUD["Budget Allocator<br/><code>budget/allocator.py</code><br/><i>Stratified sampling</i>"]
        SA["Schema Architect<br/><code>llm/schema_locker.py</code><br/><i>Pass 1: 1 LLM call</i>"]
    end

    subgraph "Phase 2 — Generate"
        SB["Scenario Builder<br/><code>llm/scenario_builder.py</code><br/><i>Pass 2: N LLM calls</i>"]
    end

    subgraph "Phase 3 — Score"
        QS["Quality Scorer<br/><code>scoring/</code>"]
    end

    Output["GenerationResult<br/><i>scenarios + quality_report + metadata</i>"]

    Input --> V
    V -->|"is_valid"| DFS
    DFS -->|"all paths"| SEL
    SEL -->|"covering paths"| BUD
    BUD -->|"assignments"| SA
    SA -->|"locked fields"| SB
    SB -->|"raw scenarios"| QS
    QS --> Output
```

### Quality Metrics

| Metric | What It Measures | How |
|---|---|---|
| **Transition Coverage** | % of graph edges exercised across all scenarios | Set union of all scenario edge-sets vs. total graph edges |
| **Diversity Score** | Textual variety across scenario descriptions | Mean pairwise Jaccard distance (token-level, stop-words filtered) |
| **Behavior Coverage** | % of the archetype taxonomy represented | Count of distinct archetypes assigned across scenarios |

---

## Project Structure

```
scenario_generator/
├── __init__.py              # create_scenarios() — the public API
├── cli.py                   # Typer CLI (generate, validate, paths)
├── graph/
│   ├── validator.py         # Phase 0: BFS reachability, SCC detection
│   ├── traversal.py         # Phase 1a: DFS with k=1 loop unrolling
│   └── selector.py          # Phase 1a: Greedy max-coverage selection
├── budget/
│   └── allocator.py         # Phase 1b: Stratified sampling + archetype matrix
├── llm/
│   ├── client.py            # LLMClientProtocol (ABC), MockLLMClient, OpenAILLMClient
│   ├── schema_locker.py     # SchemaArchitect — Pass 1 field discovery
│   └── scenario_builder.py  # ScenarioBuilder — Pass 2 per-path generation
├── scoring/
│   ├── coverage.py          # Transition coverage calculation
│   ├── diversity.py         # Jaccard distance computation
│   └── behavior.py          # Archetype coverage check
├── schemas/
│   ├── base.py              # Pydantic models (BaseScenario, QualityReport, etc.)
│   └── dynamic.py           # Runtime model creation via create_model()
examples/
├── medical_receptionist.json       # Input: clinic appointment agent
├── medical_receptionist_output.json# Output: 10 generated scenarios
├── drive_through.json              # Input: fast-food ordering agent
└── drive_through_output.json       # Output: 10 generated scenarios
```

The package is **library-first**: `create_scenarios()` is a pure function that takes a dict and returns a dict. The CLI is a thin wrapper. This means the engine can be embedded in CI pipelines, test harnesses, or API services without any CLI dependency.

---

## Programmatic Usage

```python
from scenario_generator import create_scenarios
import json

with open("examples/medical_receptionist.json") as f:
    config = json.load(f)

result = create_scenarios(config, num_scenarios=10, mode="mock")

# result["scenarios"]       → list of test case dicts
# result["quality_report"]  → {transition_coverage, diversity_score, behavior_coverage, ...}
# result["metadata"]        → {paths_enumerated, locked_schema_keys, llm_calls_made, ...}
```

---

## Dependencies

| Package | Role |
|---|---|
| `networkx` | Graph traversal, SCC detection, reachability analysis |
| `pydantic` | Schema validation + runtime `create_model()` for dynamic fields |
| `openai` | GPT-4o Structured Outputs (only when `mode="openai"`) |
| `typer` | CLI interface |
| `rich` | Terminal output formatting |
