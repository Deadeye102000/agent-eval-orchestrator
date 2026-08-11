import pytest
from pydantic import ValidationError

from agent_eval_orchestrator.types import (
    EvalScenario,
    GradedResult,
    RegressionFinding,
    ScoreBreakdown,
    Transcript,
)


def test_eval_scenario_schema_and_instantiation() -> None:
    data = {
        "id": "scenario-001",
        "input": {"prompt": "Run benchmark test"},
        "expected_behavior_description": "Agent completes task within budget",
    }
    scenario = EvalScenario(**data)
    assert scenario.id == "scenario-001"
    assert scenario.input == {"prompt": "Run benchmark test"}
    expected = "Agent completes task within budget"
    assert scenario.expected_behavior_description == expected

    schema = EvalScenario.model_json_schema()
    assert "id" in schema["properties"]
    assert "input" in schema["properties"]
    assert "expected_behavior_description" in schema["properties"]

    with pytest.raises(ValidationError):
        EvalScenario(id="scenario-001")  # Missing required fields


def test_transcript_schema_and_instantiation() -> None:
    data = {
        "scenario_id": "scenario-001",
        "agent_version": "v1.2.0",
        "steps": [{"action": "tool_call", "name": "search"}],
        "final_output": "Task finished successfully.",
    }
    transcript = Transcript(**data)
    assert transcript.scenario_id == "scenario-001"
    assert transcript.agent_version == "v1.2.0"
    assert len(transcript.steps) == 1
    assert transcript.final_output == "Task finished successfully."

    schema = Transcript.model_json_schema()
    assert "scenario_id" in schema["properties"]
    assert "agent_version" in schema["properties"]
    assert "steps" in schema["properties"]
    assert "final_output" in schema["properties"]

    with pytest.raises(ValidationError):
        Transcript(scenario_id="scenario-001", agent_version="v1.0")


def test_score_breakdown_schema_and_instantiation() -> None:
    # With task_success as float
    scores = ScoreBreakdown(
        task_success=1.0,
        guardrail_adherence=0.98,
        latency_ms=450.5,
        cost_usd=0.012,
    )
    assert scores.task_success == 1.0
    assert scores.guardrail_adherence == 0.98
    assert scores.latency_ms == 450.5
    assert scores.cost_usd == 0.012

    # With task_success as None
    scores_none = ScoreBreakdown(
        task_success=None,
        guardrail_adherence=1.0,
        latency_ms=100.0,
        cost_usd=0.005,
    )
    assert scores_none.task_success is None

    schema = ScoreBreakdown.model_json_schema()
    assert "guardrail_adherence" in schema["properties"]
    assert "latency_ms" in schema["properties"]
    assert "cost_usd" in schema["properties"]


def test_graded_result_schema_and_instantiation() -> None:
    scores_data = {
        "task_success": 0.9,
        "guardrail_adherence": 1.0,
        "latency_ms": 320.0,
        "cost_usd": 0.008,
    }
    result = GradedResult(
        scenario_id="scenario-001",
        scores=scores_data,  # Pydantic v2 automatically parses nested dicts
        notes="Passed with high accuracy.",
    )
    assert result.scenario_id == "scenario-001"
    assert isinstance(result.scores, ScoreBreakdown)
    assert result.scores.task_success == 0.9
    assert result.notes == "Passed with high accuracy."

    schema = GradedResult.model_json_schema()
    assert "scenario_id" in schema["properties"]
    assert "scores" in schema["properties"]
    assert "notes" in schema["properties"]

    with pytest.raises(ValidationError):
        GradedResult(
            scenario_id="scenario-001",
            scores="invalid_scores",
            notes="Failed",
        )


def test_regression_finding_schema_and_instantiation() -> None:
    finding = RegressionFinding(
        metric="latency_ms",
        baseline_value=250.0,
        candidate_value=400.0,
        delta=150.0,
        is_regression=True,
        confidence=0.95,
    )
    assert finding.metric == "latency_ms"
    assert finding.baseline_value == 250.0
    assert finding.candidate_value == 400.0
    assert finding.delta == 150.0
    assert finding.is_regression is True
    assert finding.confidence == 0.95

    schema = RegressionFinding.model_json_schema()
    assert "metric" in schema["properties"]
    assert "baseline_value" in schema["properties"]
    assert "candidate_value" in schema["properties"]
    assert "delta" in schema["properties"]
    assert "is_regression" in schema["properties"]
    assert "confidence" in schema["properties"]

    with pytest.raises(ValidationError):
        RegressionFinding(
            metric="cost",
            baseline_value=1.0,
            candidate_value=2.0,
            delta=1.0,
            is_regression="not_a_bool",
            confidence="high",
        )
