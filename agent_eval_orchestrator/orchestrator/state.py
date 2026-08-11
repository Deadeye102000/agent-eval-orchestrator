"""State schema for the agent evaluation pipeline."""

import operator
from typing import Annotated, Any, TypedDict

from agent_eval_orchestrator.types import (
    EvalScenario,
    GradedResult,
    RegressionFinding,
    TargetAgent,
    Transcript,
)


class EvalPipelineState(TypedDict, total=False):
    """Shared state dictionary passed between nodes in the evaluation pipeline."""

    scenarios: list[EvalScenario]
    target_agent: TargetAgent | Any
    baseline_results: list[GradedResult]
    transcripts: list[Transcript]
    graded_results: list[GradedResult]
    regression_findings: list[RegressionFinding]
    final_verdict: str
    subagent_traces: Annotated[list[dict[str, Any]], operator.add]
    execution_trace: Annotated[list[str], operator.add]
