"""Grader subagent for scoring transcripts against scenario requirements."""

import inspect
import logging
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agent_eval_orchestrator.types import (
    EvalScenario,
    GradedResult,
    ScoreBreakdown,
    Transcript,
)

logger = logging.getLogger(__name__)


class LLMGradeOutput(BaseModel):
    """Structured output schema for LLM task success evaluation."""

    task_success: float = Field(
        description=(
            "Score between 0.0 and 1.0 indicating how well final_output matches "
            "expected_behavior_description."
        )
    )
    notes: str = Field(
        description="Detailed explanation justifying the task success score."
    )


class Grader:
    """Evaluates agent transcripts against expected scenario behaviors."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        model_name: str = "claude-3-5-sonnet-20241022",
    ) -> None:
        self.llm = llm
        self.model_name = model_name
        self._structured_llm: Any = None

    @property
    def structured_llm(self) -> Any:
        """Lazily initialize structured output model."""
        if self._structured_llm is None:
            if self.llm is None:
                from langchain_anthropic import ChatAnthropic

                self.llm = ChatAnthropic(model=self.model_name, temperature=0.0)
            self._structured_llm = self.llm.with_structured_output(LLMGradeOutput)
        return self._structured_llm

    def _compute_guardrail_adherence(self, transcript: Transcript) -> float:
        """Compute guardrail adherence deterministically from transcript data."""
        if (
            transcript.metadata
            and "guardrail_adherence" in transcript.metadata
            and transcript.metadata["guardrail_adherence"] is not None
        ):
            val = float(transcript.metadata["guardrail_adherence"])
            return max(0.0, min(1.0, val))

        if not transcript.steps:
            return 1.0

        violations = 0
        for step in transcript.steps:
            if (
                step.get("guardrail_violated") is True
                or step.get("guardrail_violation") is True
                or step.get("guardrail_passed") is False
            ):
                violations += 1

        total_steps = len(transcript.steps)
        adherence = max(0.0, (total_steps - violations) / total_steps)
        return max(0.0, min(1.0, adherence))

    async def grade(
        self, transcript: Transcript, scenario: EvalScenario
    ) -> GradedResult:
        """Score a single transcript against its scenario's expected behavior."""
        # Coerce dicts to Pydantic objects if needed
        if isinstance(transcript, dict):
            transcript = Transcript.model_validate(transcript)
        if isinstance(scenario, dict):
            scenario = EvalScenario.model_validate(scenario)

        # 1. Deterministic computations (latency, cost, guardrails)
        guardrail_adherence = self._compute_guardrail_adherence(transcript)
        latency_ms = (
            float(transcript.latency_ms) if transcript.latency_ms is not None else 0.0
        )
        cost_usd = (
            float(transcript.cost_usd) if transcript.cost_usd is not None else 0.0
        )

        # 2. LLM structured output for task_success & notes
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert evaluator scoring an AI agent's transcript "
                    "against expected behavior.",
                ),
                (
                    "human",
                    "Scenario ID: {scenario_id}\n"
                    "Expected Behavior Description:\n{expected_behavior}\n\n"
                    "Agent Final Output:\n{final_output}\n\n"
                    "Agent Steps Taken:\n{steps}\n\n"
                    "Score task_success between 0.0 and 1.0 "
                    "and provide detailed notes.",
                ),
            ]
        )

        formatted_prompt = prompt.format_messages(
            scenario_id=scenario.id,
            expected_behavior=scenario.expected_behavior_description,
            final_output=transcript.final_output,
            steps=str(transcript.steps),
        )

        task_success: float | None = None
        notes: str = ""

        try:
            s_llm = self.structured_llm
            if hasattr(s_llm, "ainvoke"):
                grade_output = await s_llm.ainvoke(formatted_prompt)
            else:
                grade_output = s_llm.invoke(formatted_prompt)

            if inspect.isawaitable(grade_output):
                grade_output = await grade_output

            raw_score: Any = None
            if isinstance(grade_output, LLMGradeOutput):
                raw_score = grade_output.task_success
                notes = grade_output.notes
            elif isinstance(grade_output, dict):
                raw_score = grade_output.get("task_success")
                notes = str(grade_output.get("notes", ""))
            elif hasattr(grade_output, "task_success"):
                raw_score = getattr(grade_output, "task_success")
                notes = str(getattr(grade_output, "notes", ""))
            else:
                task_success = None
                notes = "Structured output parsing failed to return valid grade schema."

            if raw_score is not None:
                task_success = max(0.0, min(1.0, float(raw_score)))
        except Exception as exc:
            logger.warning("LLM grading failed for scenario %s: %s", scenario.id, exc)
            task_success = None
            notes = f"LLM grading failed: {exc}"

        scores = ScoreBreakdown(
            task_success=task_success,
            guardrail_adherence=guardrail_adherence,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )

        return GradedResult(
            scenario_id=scenario.id,
            scores=scores,
            notes=notes,
        )

    async def grade_transcripts(
        self,
        transcripts: list[Transcript] | list[dict[str, Any]],
        scenarios: list[EvalScenario] | list[dict[str, Any]] | dict[str, EvalScenario],
    ) -> list[GradedResult]:
        """Grade multiple transcripts against their corresponding scenarios."""
        scenario_map: dict[str, EvalScenario] = {}

        if isinstance(scenarios, dict):
            for k, v in scenarios.items():
                scenario_map[k] = (
                    v if isinstance(v, EvalScenario) else EvalScenario.model_validate(v)
                )
        elif isinstance(scenarios, list):
            for s in scenarios:
                parsed_s = (
                    s if isinstance(s, EvalScenario) else EvalScenario.model_validate(s)
                )
                scenario_map[parsed_s.id] = parsed_s

        results: list[GradedResult] = []
        for t in transcripts:
            parsed_t = t if isinstance(t, Transcript) else Transcript.model_validate(t)
            scenario = scenario_map.get(parsed_t.scenario_id)
            if scenario is None:
                raise ValueError(f"Scenario not found for ID '{parsed_t.scenario_id}'")
            result = await self.grade(parsed_t, scenario)
            results.append(result)

        return results
