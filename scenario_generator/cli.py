"""CLI entry point for the scenario generator.

Usage:
    python -m scenario_generator generate --input config.json --n 10
    scenario-generator generate --input config.json --n 10
"""

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from scenario_generator import create_scenarios

app = typer.Typer(
    name="scenario-generator",
    help="Automatic test scenario generator for Voice Agents.",
)
console = Console()


@app.command()
def generate(
    input: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Path to the agent configuration JSON file.",
        exists=True,
        readable=True,
    ),
    n: int = typer.Option(
        5,
        "--n",
        "-n",
        help="Number of test scenarios to generate.",
        min=1,
    ),
    model: str = typer.Option(
        "gpt-4o",
        "--model",
        "-m",
        help="OpenAI model to use.",
    ),
    mode: str = typer.Option(
        "mock",
        "--mode",
        help="LLM mode: 'mock' for offline testing, 'openai' for real API.",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Write results to this file (JSON). Defaults to stdout.",
    ),
) -> None:
    """Generate test scenarios from a Voice Agent configuration."""
    with open(input) as f:
        input_json = json.load(f)

    console.print(f"[bold]Generating {n} scenarios…[/bold]")
    console.print(f"  Mode: {mode}")
    console.print(f"  Model: {model}")
    console.print(f"  Input: {input}")

    try:
        result = create_scenarios(input_json, n, mode=mode, model=model)
    except ValueError as exc:
        console.print(f"[red]Validation Error:[/red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[red]Generation Error:[/red] {exc}")
        raise typer.Exit(code=1)

    # ── Display quality report ──
    qr = result["quality_report"]
    table = Table(title="Quality Report")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Transition Coverage", f"{qr['transition_coverage']}%")
    table.add_row("Diversity Score", f"{qr['diversity_score']}")
    table.add_row("Behavior Coverage", f"{qr['behavior_coverage']}%")
    table.add_row("Uncovered Transitions", str(len(qr["uncovered_transitions"])))
    console.print(table)

    if qr["warnings"]:
        console.print("[yellow]Warnings:[/yellow]")
        for w in qr["warnings"]:
            console.print(f"  ⚠ {w}")

    # ── Display metadata ──
    meta = result["metadata"]
    console.print(f"\n[dim]States: {meta['total_graph_states']} | "
                  f"Edges: {meta['total_graph_edges']} | "
                  f"Paths enumerated: {meta['paths_enumerated']} | "
                  f"Paths selected: {meta['paths_selected']} | "
                  f"LLM calls: {meta['llm_calls_made']} | "
                  f"Schema keys: {meta['locked_schema_keys']}[/dim]")

    # ── Output results ──
    formatted = json.dumps(result, indent=2, ensure_ascii=False)

    if output:
        output.write_text(formatted, encoding="utf-8")
        console.print(f"\n[green]Results written to {output}[/green]")
    else:
        console.print("\n[bold]Scenarios:[/bold]")
        console.print(formatted)


@app.command()
def validate(
    input: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Path to the agent configuration JSON file.",
        exists=True,
        readable=True,
    ),
) -> None:
    """Run pre-flight validation on an agent configuration (no LLM calls)."""
    from scenario_generator.graph.validator import validate_graph

    with open(input) as f:
        input_json = json.load(f)

    report = validate_graph(input_json)

    if report.is_valid:
        console.print("[green]Graph is valid.[/green]")
    else:
        console.print("[red]Graph has errors:[/red]")
        for e in report.errors:
            console.print(f"  ✗ {e}")

    if report.warnings:
        console.print("[yellow]Warnings:[/yellow]")
        for w in report.warnings:
            console.print(f"  ⚠ {w}")

    raise typer.Exit(code=0 if report.is_valid else 1)


@app.command()
def paths(
    input: Path = typer.Option(
        ...,
        "--input",
        "-i",
        help="Path to the agent configuration JSON file.",
        exists=True,
        readable=True,
    ),
) -> None:
    """Enumerate and display all graph paths (no LLM calls)."""
    from scenario_generator.graph.traversal import enumerate_paths
    from scenario_generator.graph.selector import select_covering_paths

    with open(input) as f:
        input_json = json.load(f)

    all_paths = enumerate_paths(input_json)
    console.print(f"[bold]Total paths enumerated: {len(all_paths)}[/bold]\n")

    for i, p in enumerate(all_paths, 1):
        console.print(f"  Path {i}: {' → '.join(p['nodes'])}")

    # Show covering set.
    all_edges: set[tuple[str, str]] = set()
    for t in input_json.get("transitions", []):
        src = t.get("from") or t.get("source", "")
        dst = t.get("to") or t.get("target", "")
        all_edges.add((src, dst))

    covering = select_covering_paths(all_paths, all_edges)
    console.print(f"\n[bold]Minimum covering set: {len(covering)} paths[/bold]")
    for i, p in enumerate(covering, 1):
        console.print(f"  Cover {i}: {' → '.join(p['nodes'])}")


def _main() -> None:
    app()


if __name__ == "__main__":
    _main()
