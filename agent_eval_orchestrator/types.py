"""Type definitions and Pydantic v2 models for agent evaluation."""

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


@runtime_checkable
class TargetAgent(Protocol):
    """Protocol for target agents evaluated by the orchestrator."""

    async def invoke(self, input: dict[str, Any]) -> dict[str, Any]: ...


class EvalScenario(BaseModel):
    id: str
    input: dict[str, Any]
    expected_behavior_description: str


class Transcript(BaseModel):
    scenario_id: str
    agent_version: str
    steps: list[dict[str, Any]]
    final_output: str
    latency_ms: float | None = None
    cost_usd: float | None = None
    tokens_used: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoreBreakdown(BaseModel):
    task_success: float | None = None
    guardrail_adherence: float
    latency_ms: float
    cost_usd: float


class GradedResult(BaseModel):
    scenario_id: str
    scores: ScoreBreakdown
    notes: str


class RegressionFinding(BaseModel):
    metric: str
    baseline_value: float
    candidate_value: float
    delta: float
    is_regression: bool
    confidence: float
