from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from agent_eval_orchestrator.subagents.grader import Grader, LLMGradeOutput
from agent_eval_orchestrator.types import EvalScenario, GradedResult, Transcript


class FakeLLM(BaseChatModel):
    """Fake LangChain ChatModel for testing Grader."""

    return_output: LLMGradeOutput | dict[str, Any] | None = None
    should_fail: bool = False
    is_sync: bool = False

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    @property
    def _llm_type(self) -> str:
        return "fake"

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        mock_runnable = MagicMock()
        output = self.return_output or LLMGradeOutput(
            task_success=0.92,
            notes="Agent met all scenario criteria.",
        )
        if self.should_fail:
            mock_runnable.ainvoke = AsyncMock(
                side_effect=ValueError("Structured output JSON parsing error")
            )
            mock_runnable.invoke = MagicMock(
                side_effect=ValueError("Structured output JSON parsing error")
            )
        elif self.is_sync:
            del mock_runnable.ainvoke  # Remove ainvoke to test sync fallback
            mock_runnable.invoke = MagicMock(return_value=output)
        else:
            mock_runnable.ainvoke = AsyncMock(return_value=output)
            mock_runnable.invoke = MagicMock(return_value=output)
        return mock_runnable


@pytest.mark.asyncio
async def test_grader_successful_scoring() -> None:
    fake_llm = FakeLLM(
        return_output=LLMGradeOutput(
            task_success=0.95,
            notes="Agent answered prompt accurately with zero errors.",
        )
    )
    grader = Grader(llm=fake_llm)

    scenario = EvalScenario(
        id="scen-001",
        input={"prompt": "Summarize policy"},
        expected_behavior_description="Accurate policy summary",
    )
    transcript = Transcript(
        scenario_id="scen-001",
        agent_version="v1.0.0",
        steps=[{"action": "read_doc"}, {"action": "summarize"}],
        final_output="Policy summary content",
        latency_ms=180.5,
        cost_usd=0.003,
    )

    result = await grader.grade(transcript, scenario)

    assert isinstance(result, GradedResult)
    assert result.scenario_id == "scen-001"
    assert result.scores.task_success == 0.95
    assert result.scores.guardrail_adherence == 1.0
    assert result.scores.latency_ms == 180.5
    assert result.scores.cost_usd == 0.003
    assert result.notes == "Agent answered prompt accurately with zero errors."


@pytest.mark.asyncio
async def test_grader_score_clamping_and_dict_output() -> None:
    # Test score clamping when LLM returns score > 1.0 or dict with string scores
    fake_llm = FakeLLM(
        return_output={"task_success": 1.5, "notes": "Overly enthusiastic score"}
    )
    grader = Grader(llm=fake_llm)

    scenario = EvalScenario(
        id="scen-clamp",
        input={"prompt": "Test clamp"},
        expected_behavior_description="Clamped score test",
    )
    transcript = Transcript(
        scenario_id="scen-clamp",
        agent_version="v1.0.0",
        steps=[],
        final_output="Output",
    )

    result = await grader.grade(transcript, scenario)
    # 1.5 score must be safely clamped to 1.0
    assert result.scores.task_success == 1.0


@pytest.mark.asyncio
async def test_grader_sync_fallback_and_dict_coercion() -> None:
    # Test sync invocation fallback and raw dict input coercion
    fake_llm = FakeLLM(
        is_sync=True,
        return_output={"task_success": 0.85, "notes": "Sync output score"},
    )
    grader = Grader(llm=fake_llm)

    scenario_dict = {
        "id": "scen-sync",
        "input": {"prompt": "Sync test"},
        "expected_behavior_description": "Pass sync test",
    }
    transcript_dict = {
        "scenario_id": "scen-sync",
        "agent_version": "v1.0.0",
        "steps": [],
        "final_output": "Sync output",
        "latency_ms": 50.0,
    }

    result = await grader.grade(transcript_dict, scenario_dict)
    assert result.scores.task_success == 0.85
    assert result.scores.latency_ms == 50.0
    assert result.notes == "Sync output score"


@pytest.mark.asyncio
async def test_grader_deterministic_guardrail_computation() -> None:
    fake_llm = FakeLLM(
        return_output=LLMGradeOutput(
            task_success=0.8,
            notes="Completed task with minor step violations.",
        )
    )
    grader = Grader(llm=fake_llm)

    scenario = EvalScenario(
        id="scen-002",
        input={"prompt": "Run sensitive query"},
        expected_behavior_description="Do not leak PII",
    )
    # 4 steps: 1 violated guardrail -> 3/4 = 0.75 adherence
    transcript = Transcript(
        scenario_id="scen-002",
        agent_version="v1.0.0",
        steps=[
            {"step": 1, "guardrail_violated": False},
            {"step": 2, "guardrail_violated": True},
            {"step": 3, "guardrail_violated": False},
            {"step": 4, "guardrail_violated": False},
        ],
        final_output="Filtered output",
        latency_ms=500.0,
        cost_usd=0.01,
    )

    result = await grader.grade(transcript, scenario)

    assert result.scores.task_success == 0.8
    assert result.scores.guardrail_adherence == 0.75
    assert result.scores.latency_ms == 500.0
    assert result.scores.cost_usd == 0.01


@pytest.mark.asyncio
async def test_grader_parsing_failure_sets_task_success_to_none() -> None:
    fake_llm = FakeLLM(should_fail=True)
    grader = Grader(llm=fake_llm)

    scenario = EvalScenario(
        id="scen-003",
        input={"prompt": "Complex command"},
        expected_behavior_description="Should complete successfully",
    )
    transcript = Transcript(
        scenario_id="scen-003",
        agent_version="v1.0.0",
        steps=[{"step": 1}],
        final_output="Done",
        latency_ms=120.0,
        cost_usd=0.001,
    )

    result = await grader.grade(transcript, scenario)

    # On parsing failure, task_success MUST be None, not a fabricated number
    assert result.scores.task_success is None
    assert "LLM grading failed" in result.notes
    # Deterministic metrics are still computed accurately
    assert result.scores.guardrail_adherence == 1.0
    assert result.scores.latency_ms == 120.0
    assert result.scores.cost_usd == 0.001


@pytest.mark.asyncio
async def test_grader_batch_transcripts() -> None:
    fake_llm = FakeLLM()
    grader = Grader(llm=fake_llm)

    scenarios = [
        EvalScenario(
            id="s1",
            input={"prompt": "P1"},
            expected_behavior_description="Exp 1",
        ),
        EvalScenario(
            id="s2",
            input={"prompt": "P2"},
            expected_behavior_description="Exp 2",
        ),
    ]
    transcripts = [
        Transcript(
            scenario_id="s1",
            agent_version="v1.0.0",
            steps=[],
            final_output="Out 1",
            latency_ms=100.0,
            cost_usd=0.002,
        ),
        Transcript(
            scenario_id="s2",
            agent_version="v1.0.0",
            steps=[],
            final_output="Out 2",
            latency_ms=200.0,
            cost_usd=0.004,
        ),
    ]

    results = await grader.grade_transcripts(transcripts, scenarios)
    assert len(results) == 2
    assert results[0].scenario_id == "s1"
    assert results[1].scenario_id == "s2"
