"""Scoped task execution tools for sub-agents."""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool

from agent_eval_orchestrator.subagents.grader import Grader
from agent_eval_orchestrator.subagents.regression_analyst import RegressionAnalyst
from agent_eval_orchestrator.subagents.scenario_runner import ScenarioRunner
from agent_eval_orchestrator.types import (
    EvalScenario,
    GradedResult,
    RegressionFinding,
    TargetAgent,
    Transcript,
)


@tool
async def run_scenarios_tool(
    scenarios: list[EvalScenario] | list[dict[str, Any]],
    target_agent: TargetAgent | Any,
    runs_per_scenario: int = 3,
) -> list[Transcript]:
    """Scoped tool for ScenarioRunner sub-agent to execute scenarios."""
    parsed_scenarios = [
        s if isinstance(s, EvalScenario) else EvalScenario.model_validate(s)
        for s in scenarios
    ]
    runner = ScenarioRunner(agent=target_agent, runs_per_scenario=runs_per_scenario)
    return await runner.run(parsed_scenarios)


@tool
async def grade_transcripts_tool(
    transcripts: list[Transcript] | list[dict[str, Any]],
    scenarios: list[EvalScenario] | list[dict[str, Any]],
    llm: BaseChatModel | None = None,
) -> list[GradedResult]:
    """Scoped tool for Grader sub-agent to score transcripts."""
    grader = Grader(llm=llm)
    return await grader.grade_transcripts(transcripts, scenarios)


@tool
def analyze_regression_tool(
    candidate_results: list[GradedResult] | list[dict[str, Any]],
    baseline_results: list[GradedResult] | list[dict[str, Any]],
    thresholds: dict[str, float] | None = None,
) -> list[RegressionFinding]:
    """Scoped tool for RegressionAnalyst sub-agent to detect metric regressions."""
    parsed_candidate = [
        r if isinstance(r, GradedResult) else GradedResult.model_validate(r)
        for r in candidate_results
    ]
    parsed_baseline = [
        r if isinstance(r, GradedResult) else GradedResult.model_validate(r)
        for r in baseline_results
    ]
    analyst = RegressionAnalyst(thresholds=thresholds)
    return analyst.analyze(parsed_candidate, parsed_baseline)
