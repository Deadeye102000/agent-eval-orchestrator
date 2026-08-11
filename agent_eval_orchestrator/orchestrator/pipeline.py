"""LangGraph evaluation pipeline definition."""

from typing import Any

from langgraph.graph import END, START, StateGraph

from agent_eval_orchestrator.orchestrator.state import EvalPipelineState
from agent_eval_orchestrator.orchestrator.subagents import (
    GRADER_SUBAGENT,
    REGRESSION_ANALYST_SUBAGENT,
    SCENARIO_RUNNER_SUBAGENT,
    spawn_subagent,
)
from agent_eval_orchestrator.orchestrator.tools import (
    analyze_regression_tool,
    grade_transcripts_tool,
    run_scenarios_tool,
)


async def run_scenarios_node(state: EvalPipelineState) -> dict[str, Any]:
    """Node 1: Delegate scenario execution to scenario_runner sub-agent."""
    scenarios = state.get("scenarios", [])
    target_agent = state.get("target_agent")

    spawn_result = await spawn_subagent(
        subagent_spec=SCENARIO_RUNNER_SUBAGENT,
        task_payload={
            "scenarios": scenarios,
            "target_agent": target_agent,
            "runs_per_scenario": 3,
        },
        tool_to_call=run_scenarios_tool,
    )

    return {
        "transcripts": spawn_result["result"],
        "subagent_traces": [spawn_result["subagent_trace"]],
        "execution_trace": ["run_scenarios"],
    }


async def grade_node(state: EvalPipelineState) -> dict[str, Any]:
    """Node 2: Delegate grading to grader sub-agent."""
    transcripts = state.get("transcripts", [])
    scenarios = state.get("scenarios", [])

    spawn_result = await spawn_subagent(
        subagent_spec=GRADER_SUBAGENT,
        task_payload={
            "transcripts": transcripts,
            "scenarios": scenarios,
        },
        tool_to_call=grade_transcripts_tool,
    )

    return {
        "graded_results": spawn_result["result"],
        "subagent_traces": [spawn_result["subagent_trace"]],
        "execution_trace": ["grade"],
    }


async def analyze_regression_node(state: EvalPipelineState) -> dict[str, Any]:
    """Node 3: Delegate regression analysis to regression_analyst sub-agent."""
    candidate_results = state.get("graded_results", [])
    baseline_results = state.get("baseline_results", [])

    spawn_result = await spawn_subagent(
        subagent_spec=REGRESSION_ANALYST_SUBAGENT,
        task_payload={
            "candidate_results": candidate_results,
            "baseline_results": baseline_results,
        },
        tool_to_call=analyze_regression_tool,
    )

    return {
        "regression_findings": spawn_result["result"],
        "subagent_traces": [spawn_result["subagent_trace"]],
        "execution_trace": ["analyze_regression"],
    }


async def synthesize_verdict_node(state: EvalPipelineState) -> dict[str, Any]:
    """Node 4: Synthesize final evaluation verdict citing sub-agent evidence."""
    transcripts = state.get("transcripts", [])
    graded_results = state.get("graded_results", [])
    regression_findings = state.get("regression_findings", [])
    subagent_traces = state.get("subagent_traces", [])

    regressions = [f for f in regression_findings if f.is_regression]
    overall_status = "FAILED (REGRESSION DETECTED)" if regressions else "PASSED"

    # Compile verdict report citing evidence from each sub-agent output
    report_lines = [
        f"=== EVALUATION VERDICT: {overall_status} ===",
        "",
        "1. Sub-Agent Delegation Evidence:",
        f"   - Spawned Sub-Agents: {[t['subagent'] for t in subagent_traces]}",
        f"   - ScenarioRunner Trace: {len(transcripts)} transcripts produced.",
        f"   - Grader Trace: {len(graded_results)} transcripts scored.",
        f"   - RegressionAnalyst Trace: {len(regression_findings)} metrics.",
        "",
        "2. Detailed Sub-Agent Findings:",
    ]

    for g in graded_results:
        task_score = (
            f"{g.scores.task_success:.2f}"
            if g.scores.task_success is not None
            else "N/A"
        )
        report_lines.append(
            f"   - [Grader] Scenario '{g.scenario_id}': task_success={task_score}, "
            f"guardrails={g.scores.guardrail_adherence:.2f}, "
            f"latency={g.scores.latency_ms:.1f}ms, cost=${g.scores.cost_usd:.4f}"
        )

    report_lines.append("")
    report_lines.append("3. Regression Findings & Flakiness Verification:")
    if not regression_findings:
        report_lines.append("   - No regression metrics found.")
    else:
        for f in regression_findings:
            flag_str = "REGRESSION" if f.is_regression else "NO REGRESSION (FLAKY/PASS)"
            report_lines.append(
                f"   - [RegressionAnalyst] Metric '{f.metric}': "
                f"baseline={f.baseline_value}, candidate={f.candidate_value}, "
                f"delta={f.delta}, status={flag_str}, confidence={f.confidence}"
            )

    verdict_text = "\n".join(report_lines)

    return {
        "final_verdict": verdict_text,
        "execution_trace": ["synthesize_verdict"],
    }


def create_eval_pipeline() -> Any:
    """Build and compile the explicit LangGraph StateGraph evaluation pipeline."""
    graph = StateGraph(EvalPipelineState)

    graph.add_node("run_scenarios", run_scenarios_node)
    graph.add_node("grade", grade_node)
    graph.add_node("analyze_regression", analyze_regression_node)
    graph.add_node("synthesize_verdict", synthesize_verdict_node)

    graph.add_edge(START, "run_scenarios")
    graph.add_edge("run_scenarios", "grade")
    graph.add_edge("grade", "analyze_regression")
    graph.add_edge("analyze_regression", "synthesize_verdict")
    graph.add_edge("synthesize_verdict", END)

    return graph.compile()
