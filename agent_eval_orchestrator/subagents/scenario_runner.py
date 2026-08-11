"""Scenario runner subagent."""

import time
from typing import Any

from agent_eval_orchestrator.types import EvalScenario, TargetAgent, Transcript


class ScenarioRunner:
    """Executes evaluation scenarios against a target agent."""

    def __init__(self, agent: TargetAgent, runs_per_scenario: int = 3) -> None:
        self.agent = agent
        self.runs_per_scenario = runs_per_scenario

    async def run_scenario(
        self, scenario: EvalScenario | dict[str, Any]
    ) -> list[Transcript]:
        """Execute a single scenario multiple times for noise tolerance."""
        if isinstance(scenario, dict):
            scenario = EvalScenario.model_validate(scenario)

        transcripts: list[Transcript] = []
        for _ in range(self.runs_per_scenario):
            start_time = time.perf_counter()
            try:
                raw_response = await self.agent.invoke(scenario.input)
                response = (
                    raw_response
                    if isinstance(raw_response, dict)
                    else {"output": str(raw_response)}
                )
            except Exception as exc:
                response = {
                    "output": f"Agent execution error: {exc}",
                    "metadata": {"error": str(exc)},
                }

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            agent_version = str(response.get("agent_version", "1.0.0"))
            steps = response.get("steps", [])
            if not isinstance(steps, list):
                steps = [{"step": 1, "output": str(steps)}]

            final_output = str(response.get("final_output", response.get("output", "")))
            cost_usd = (
                float(response["cost_usd"])
                if response.get("cost_usd") is not None
                else None
            )
            tokens_used = (
                int(response["tokens_used"])
                if response.get("tokens_used") is not None
                else None
            )
            latency_ms = (
                float(response["latency_ms"])
                if response.get("latency_ms") is not None
                else elapsed_ms
            )

            metadata = response.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {"raw_metadata": str(metadata)}

            transcript = Transcript(
                scenario_id=scenario.id,
                agent_version=agent_version,
                steps=steps,
                final_output=final_output,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                tokens_used=tokens_used,
                metadata=metadata,
            )
            transcripts.append(transcript)

        return transcripts

    async def run(
        self, scenarios: list[EvalScenario] | list[dict[str, Any]]
    ) -> list[Transcript]:
        """Execute all scenarios and return collected transcripts."""
        all_transcripts: list[Transcript] = []
        for scenario in scenarios:
            scenario_transcripts = await self.run_scenario(scenario)
            all_transcripts.extend(scenario_transcripts)
        return all_transcripts
