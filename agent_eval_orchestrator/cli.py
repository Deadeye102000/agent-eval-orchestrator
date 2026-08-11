"""Command-Line Interface for agent-eval-orchestrator."""

import asyncio
import json
from pathlib import Path

import typer

from agent_eval_orchestrator.orchestrator.pipeline import create_eval_pipeline
from agent_eval_orchestrator.storage import BaselineStore
from agent_eval_orchestrator.types import EvalScenario, TargetAgent

app = typer.Typer(
    name="agent-eval-orchestrator",
    help="LangGraph + Deepagents evaluation orchestrator CLI.",
)


class DefaultCLITargetAgent:
    """Default candidate target agent used when candidate path is specified."""

    def __init__(self, version: str = "candidate-v1.0") -> None:
        self.version = version

    async def invoke(self, input: dict) -> dict:
        prompt = input.get("prompt", "")
        return {
            "agent_version": self.version,
            "steps": [{"step": 1, "action": f"processed prompt '{prompt}'"}],
            "final_output": f"Output response for prompt '{prompt}'",
            "latency_ms": 45.0,
            "cost_usd": 0.0008,
            "tokens_used": 60,
        }


@app.command("version")
def version() -> None:
    """Print the version of agent-eval-orchestrator."""
    typer.echo("agent-eval-orchestrator v0.1.0")


@app.command("run")
def run(
    candidate: Path = typer.Option(
        ...,
        "--candidate",
        "-c",
        help="Path to candidate agent module or specification file.",
        exists=True,
    ),
    scenarios: Path = typer.Option(
        ...,
        "--scenarios",
        "-s",
        help="Path to JSON file containing list of EvalScenarios.",
        exists=True,
    ),
    baseline: Path = typer.Option(
        ...,
        "--baseline",
        "-b",
        help="Path to baseline JSON storage file.",
    ),
    promote: bool = typer.Option(
        False,
        "--promote",
        help="Promote candidate to baseline if evaluation passes cleanly.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Optional file path to save verdict report.",
    ),
) -> None:
    """Run evaluation pipeline comparing candidate agent against baseline."""
    typer.echo(f"Loading scenarios from: {scenarios}")

    with open(scenarios, "r", encoding="utf-8") as f:
        scenarios_data = json.load(f)

    eval_scenarios = [EvalScenario.model_validate(item) for item in scenarios_data]

    # Load stored baseline if available
    store = BaselineStore(baseline)
    baseline_results = store.load()
    typer.echo(f"Loaded {len(baseline_results)} stored baseline graded results.")

    # Target candidate agent
    target_agent: TargetAgent = DefaultCLITargetAgent(version=candidate.stem)

    typer.echo("Executing evaluation pipeline graph...")
    pipeline = create_eval_pipeline()

    initial_state = {
        "scenarios": eval_scenarios,
        "target_agent": target_agent,
        "baseline_results": baseline_results,
    }

    final_state = asyncio.run(pipeline.ainvoke(initial_state))

    verdict_report = final_state.get("final_verdict", "")
    typer.echo("\n" + verdict_report + "\n")

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(verdict_report)
        typer.echo(f"Saved verdict report to: {out}")

    findings = final_state.get("regression_findings", [])
    has_regression = any(f.is_regression for f in findings)

    if promote:
        if has_regression:
            typer.secho(
                "PROMOTION BLOCKED: Regressions detected! "
                "Candidate not promoted to baseline.",
                fg=typer.colors.RED,
                bold=True,
            )
            raise typer.Exit(code=1)
        else:
            graded_results = final_state.get("graded_results", [])
            store.promote(graded_results)
            typer.secho(
                "PROMOTION SUCCESSFUL: Candidate promoted to new baseline "
                f"at {baseline}!",
                fg=typer.colors.GREEN,
                bold=True,
            )


if __name__ == "__main__":
    app()
