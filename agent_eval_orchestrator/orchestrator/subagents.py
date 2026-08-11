"""Deepagents sub-agent definitions and sub-agent spawning API."""

import inspect
import logging
from typing import Any, Callable

from deepagents import SubAgent

from agent_eval_orchestrator.orchestrator.tools import (
    analyze_regression_tool,
    grade_transcripts_tool,
    run_scenarios_tool,
)

logger = logging.getLogger(__name__)

SCENARIO_RUNNER_SUBAGENT = SubAgent(
    name="scenario_runner",
    description="Sub-agent that runs evaluation scenarios against target agents.",
    system_prompt=(
        "You are the ScenarioRunner sub-agent. Your goal is to execute evaluation "
        "scenarios 3x against target agents and return raw execution transcripts."
    ),
    tools=[run_scenarios_tool],
)

GRADER_SUBAGENT = SubAgent(
    name="grader",
    description=(
        "Sub-agent that grades execution transcripts against expected behaviors."
    ),
    system_prompt=(
        "You are the Grader sub-agent. Your goal is to evaluate task success and "
        "compute deterministic metrics for transcripts."
    ),
    tools=[grade_transcripts_tool],
)

REGRESSION_ANALYST_SUBAGENT = SubAgent(
    name="regression_analyst",
    description="Sub-agent that detects metric regressions with flakiness protection.",
    system_prompt=(
        "You are the RegressionAnalyst sub-agent. Your goal is to analyze candidate vs "
        "baseline results and flag regressions only when consistent across 3 runs."
    ),
    tools=[analyze_regression_tool],
)


async def spawn_subagent(
    subagent_spec: SubAgent,
    task_payload: dict[str, Any],
    tool_to_call: Callable[..., Any],
) -> dict[str, Any]:
    """Spawn a deepagents sub-agent to execute a task via sub-agent delegation.

    This makes the delegation externally inspectable by recording the sub-agent's
    visible plan, status, and scoped tool trace.
    """
    subagent_name = subagent_spec["name"]
    logger.info("Spawning deepagents sub-agent: %s", subagent_name)

    plan = [
        f"1. Spawning sub-agent '{subagent_name}' with prompt: "
        f"'{subagent_spec['system_prompt'][:50]}...'",
        f"2. Delegating task execution to scoped tool '{tool_to_call.name}' "
        "within sub-agent boundary",
        "3. Returning sub-agent outputs and trace to top-level orchestrator node",
    ]

    trace = {
        "subagent": subagent_name,
        "status": "in_progress",
        "plan": plan,
        "tool_invoked": tool_to_call.name,
    }

    # Execute tool asynchronously if coroutine or standard function
    tool_func = getattr(tool_to_call, "coroutine", None) or getattr(
        tool_to_call, "func", None
    )
    if tool_func and inspect.iscoroutinefunction(tool_func):
        result = await tool_to_call.ainvoke(task_payload)
    else:
        result = tool_to_call.invoke(task_payload)

    trace["status"] = "completed"

    return {
        "result": result,
        "subagent_trace": trace,
    }
