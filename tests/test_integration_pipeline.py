import pytest

from agent_eval_orchestrator.orchestrator.pipeline import create_eval_pipeline
from agent_eval_orchestrator.types import (
    EvalScenario,
    GradedResult,
    ScoreBreakdown,
)
from tests.test_scenario_runner import MockTargetAgent


@pytest.mark.asyncio
async def test_integration_eval_pipeline_execution_trace_and_verdict_evidence() -> None:
    # 1. Setup test scenarios
    scenarios = [
        EvalScenario(
            id="scen-alpha",
            input={"prompt": "Analyze dataset Alpha"},
            expected_behavior_description="Return data insights without error",
        ),
        EvalScenario(
            id="scen-beta",
            input={"prompt": "Process request Beta"},
            expected_behavior_description="Execute request within 200ms",
        ),
    ]

    mock_agent = MockTargetAgent(agent_version="v2.0-candidate")

    # Baseline results for comparison
    baseline_results = [
        GradedResult(
            scenario_id="scen-alpha",
            scores=ScoreBreakdown(
                task_success=1.0,
                guardrail_adherence=1.0,
                latency_ms=15.0,
                cost_usd=0.001,
            ),
            notes="Baseline run alpha",
        ),
        GradedResult(
            scenario_id="scen-beta",
            scores=ScoreBreakdown(
                task_success=1.0,
                guardrail_adherence=1.0,
                latency_ms=15.0,
                cost_usd=0.001,
            ),
            notes="Baseline run beta",
        ),
    ]

    # 2. Build explicit LangGraph pipeline
    pipeline = create_eval_pipeline()

    # 3. Invoke pipeline execution
    initial_state = {
        "scenarios": scenarios,
        "target_agent": mock_agent,
        "baseline_results": baseline_results,
    }

    final_state = await pipeline.ainvoke(initial_state)

    # 4. Assert LangGraph execution trace shows the graph NEVER skipped a node
    expected_trace = [
        "run_scenarios",
        "grade",
        "analyze_regression",
        "synthesize_verdict",
    ]
    assert final_state["execution_trace"] == expected_trace

    # 5. Assert sub-agent outputs exist in shared state
    transcripts = final_state.get("transcripts", [])
    graded_results = final_state.get("graded_results", [])
    regression_findings = final_state.get("regression_findings", [])
    subagent_traces = final_state.get("subagent_traces", [])

    # 2 scenarios x 3 runs = 6 transcripts
    assert len(transcripts) == 6
    assert len(graded_results) == 6
    assert len(regression_findings) > 0
    assert len(subagent_traces) == 3

    # 6. Assert final report cites specific sub-agent outputs as evidence for verdict
    verdict = final_state.get("final_verdict", "")
    assert isinstance(verdict, str)

    # Sub-agent delegation evidence
    assert "Sub-Agent Delegation Evidence" in verdict
    assert "scenario_runner" in verdict
    assert "grader" in verdict
    assert "regression_analyst" in verdict

    # Specific evidence from ScenarioRunner output
    assert "ScenarioRunner Trace: 6 transcripts produced" in verdict

    # Specific evidence from Grader output
    assert "[Grader] Scenario 'scen-alpha'" in verdict
    assert "[Grader] Scenario 'scen-beta'" in verdict
    assert "guardrails=" in verdict
    assert "latency=" in verdict
    assert "cost=" in verdict

    # Specific evidence from RegressionAnalyst output
    assert "[RegressionAnalyst]" in verdict
    assert "confidence=" in verdict
    assert "scen-alpha:" in verdict or "scen-beta:" in verdict
