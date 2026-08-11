from typing import Any

import pytest

from agent_eval_orchestrator.subagents.scenario_runner import ScenarioRunner
from agent_eval_orchestrator.types import EvalScenario, TargetAgent, Transcript


class MockTargetAgent:
    """Deterministic fake agent implementing the TargetAgent protocol."""

    def __init__(self, agent_version: str = "v2.1.0") -> None:
        self.agent_version = agent_version
        self.call_count = 0

    async def invoke(self, input: dict[str, Any]) -> dict[str, Any]:
        self.call_count += 1
        prompt = input.get("prompt", "default")
        return {
            "agent_version": self.agent_version,
            "steps": [{"step_number": 1, "action": f"analyzed '{prompt}'"}],
            "final_output": f"Answer to '{prompt}' (run #{self.call_count})",
            "latency_ms": 15.0,
            "cost_usd": 0.0012,
            "tokens_used": 120,
        }


class FallbackTargetAgent:
    """Fake agent that does not specify latency_ms in response."""

    def __init__(self) -> None:
        self.call_count = 0

    async def invoke(self, input: dict[str, Any]) -> dict[str, Any]:
        self.call_count += 1
        return {
            "output": "Calculated result",
            "cost_usd": 0.0005,
            "tokens_used": 50,
        }


def test_mock_agent_satisfies_protocol() -> None:
    agent = MockTargetAgent()
    assert isinstance(agent, TargetAgent)


@pytest.mark.asyncio
async def test_scenario_runner_runs_3x_per_scenario() -> None:
    agent = MockTargetAgent(agent_version="v2.1.0")
    runner = ScenarioRunner(agent=agent, runs_per_scenario=3)

    scenario = EvalScenario(
        id="scen-101",
        input={"prompt": "Summarize user feedback"},
        expected_behavior_description="Returns concise feedback summary",
    )

    transcripts = await runner.run([scenario])

    assert len(transcripts) == 3
    assert agent.call_count == 3

    for i, t in enumerate(transcripts, start=1):
        assert isinstance(t, Transcript)
        assert t.scenario_id == "scen-101"
        assert t.agent_version == "v2.1.0"
        assert t.final_output == f"Answer to 'Summarize user feedback' (run #{i})"
        assert len(t.steps) == 1
        assert t.latency_ms == 15.0
        assert t.cost_usd == 0.0012
        assert t.tokens_used == 120


@pytest.mark.asyncio
async def test_scenario_runner_multiple_scenarios() -> None:
    agent = MockTargetAgent()
    runner = ScenarioRunner(agent=agent, runs_per_scenario=3)

    scenarios = [
        EvalScenario(
            id="scen-1",
            input={"prompt": "Query 1"},
            expected_behavior_description="Answer query 1",
        ),
        EvalScenario(
            id="scen-2",
            input={"prompt": "Query 2"},
            expected_behavior_description="Answer query 2",
        ),
    ]

    transcripts = await runner.run(scenarios)

    assert len(transcripts) == 6
    assert agent.call_count == 6

    scen1_transcripts = [t for t in transcripts if t.scenario_id == "scen-1"]
    scen2_transcripts = [t for t in transcripts if t.scenario_id == "scen-2"]

    assert len(scen1_transcripts) == 3
    assert len(scen2_transcripts) == 3


@pytest.mark.asyncio
async def test_scenario_runner_custom_runs_per_scenario() -> None:
    agent = MockTargetAgent()
    runner = ScenarioRunner(agent=agent, runs_per_scenario=5)

    scenario = EvalScenario(
        id="scen-custom",
        input={"prompt": "Test custom runs"},
        expected_behavior_description="Run 5 times",
    )

    transcripts = await runner.run([scenario])
    assert len(transcripts) == 5
    assert agent.call_count == 5


@pytest.mark.asyncio
async def test_scenario_runner_fallback_latency() -> None:
    agent = FallbackTargetAgent()
    runner = ScenarioRunner(agent=agent, runs_per_scenario=3)

    scenario = EvalScenario(
        id="scen-fallback",
        input={"prompt": "Test fallback"},
        expected_behavior_description="Uses calculated elapsed time",
    )

    transcripts = await runner.run([scenario])
    assert len(transcripts) == 3
    for t in transcripts:
        assert t.latency_ms is not None
        assert t.latency_ms >= 0.0
        assert t.cost_usd == 0.0005
        assert t.tokens_used == 50
        assert t.final_output == "Calculated result"
