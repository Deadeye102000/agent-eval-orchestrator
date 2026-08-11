import json
from pathlib import Path

from typer.testing import CliRunner

from agent_eval_orchestrator.cli import app
from agent_eval_orchestrator.storage import BaselineStore
from agent_eval_orchestrator.types import GradedResult, ScoreBreakdown

runner = CliRunner()


def test_baseline_store_written_only_on_promote(tmp_path: Path) -> None:
    store_file = tmp_path / "baseline.json"
    store = BaselineStore(store_file)

    # Initial load on missing file returns empty list
    assert store.load() == []
    assert not store_file.exists()

    graded = [
        GradedResult(
            scenario_id="scen-1",
            scores=ScoreBreakdown(
                task_success=1.0,
                guardrail_adherence=1.0,
                latency_ms=100.0,
                cost_usd=0.001,
            ),
            notes="Initial baseline",
        )
    ]

    # Only written when promote is called explicitly
    store.promote(graded)
    assert store_file.exists()

    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].scenario_id == "scen-1"
    assert loaded[0].scores.task_success == 1.0


def test_cli_run_command(tmp_path: Path) -> None:
    scenarios_file = tmp_path / "scenarios.json"
    candidate_file = tmp_path / "candidate_agent.json"
    baseline_file = tmp_path / "baseline.json"

    scenarios_data = [
        {
            "id": "scenario-cli-1",
            "input": {"prompt": "CLI test prompt"},
            "expected_behavior_description": "Expected CLI behavior",
        }
    ]
    with open(scenarios_file, "w", encoding="utf-8") as f:
        json.dump(scenarios_data, f)

    candidate_file.touch()

    result = runner.invoke(
        app,
        [
            "run",
            "--candidate",
            str(candidate_file),
            "--scenarios",
            str(scenarios_file),
            "--baseline",
            str(baseline_file),
        ],
    )

    assert result.exit_code == 0
    assert "EVALUATION VERDICT" in result.output
    assert "Sub-Agent Delegation Evidence" in result.output
    # Ensure baseline was NOT created because --promote was not passed
    assert not baseline_file.exists()


def test_cli_promote_success(tmp_path: Path) -> None:
    scenarios_file = tmp_path / "scenarios.json"
    candidate_file = tmp_path / "candidate_agent.json"
    baseline_file = tmp_path / "baseline.json"

    scenarios_data = [
        {
            "id": "scenario-cli-promote",
            "input": {"prompt": "Promote test"},
            "expected_behavior_description": "Pass promotion test",
        }
    ]
    with open(scenarios_file, "w", encoding="utf-8") as f:
        json.dump(scenarios_data, f)

    candidate_file.touch()

    result = runner.invoke(
        app,
        [
            "run",
            "--candidate",
            str(candidate_file),
            "--scenarios",
            str(scenarios_file),
            "--baseline",
            str(baseline_file),
            "--promote",
        ],
    )

    assert result.exit_code == 0
    assert "PROMOTION SUCCESSFUL" in result.output
    # Now baseline file MUST exist after explicit promotion
    assert baseline_file.exists()
