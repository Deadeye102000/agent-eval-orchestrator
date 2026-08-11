"""Regression analyst subagent for detecting metric degradation
with flakiness protection.
"""

import statistics
from collections import defaultdict
from typing import Any, Sequence

from agent_eval_orchestrator.types import GradedResult, RegressionFinding

DEFAULT_THRESHOLDS: dict[str, float] = {
    "task_success": 0.05,  # Candidate score drops by > 0.05
    "guardrail_adherence": 0.05,  # Candidate score drops by > 0.05
    "latency_ms": 50.0,  # Candidate latency increases by > 50ms
    "cost_usd": 0.001,  # Candidate cost increases by > $0.001
}


class RegressionAnalyst:
    """Analyzes candidate vs baseline evaluation results for metric regressions."""

    def __init__(
        self,
        thresholds: dict[str, float] | None = None,
        min_required_runs: int = 3,
    ) -> None:
        self.thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        self.min_required_runs = min_required_runs

    def _group_by_scenario(
        self, results: Sequence[GradedResult | dict[str, Any]]
    ) -> dict[str, list[GradedResult]]:
        grouped: dict[str, list[GradedResult]] = defaultdict(list)
        for res in results:
            if isinstance(res, GradedResult):
                item = res
            else:
                item = GradedResult.model_validate(res)
            grouped[item.scenario_id].append(item)
        return grouped

    def analyze(
        self,
        candidate_results: Sequence[GradedResult | dict[str, Any]],
        baseline_results: Sequence[GradedResult | dict[str, Any]],
    ) -> list[RegressionFinding]:
        """Compare candidate results against baseline results per scenario and metric.

        Applies the flakiness guard: a metric is flagged as a regression ONLY when
        it degrades beyond the threshold across ALL repeated runs for a scenario.
        """
        candidate_grouped = self._group_by_scenario(candidate_results)
        baseline_grouped = self._group_by_scenario(baseline_results)

        findings: list[RegressionFinding] = []

        scenario_ids = sorted(
            set(candidate_grouped.keys()) | set(baseline_grouped.keys())
        )

        metrics_to_check = [
            "task_success",
            "guardrail_adherence",
            "latency_ms",
            "cost_usd",
        ]

        for scen_id in scenario_ids:
            cand_runs = candidate_grouped.get(scen_id, [])
            base_runs = baseline_grouped.get(scen_id, [])

            if not cand_runs or not base_runs:
                continue

            for metric in metrics_to_check:
                base_vals = [
                    getattr(r.scores, metric)
                    for r in base_runs
                    if getattr(r.scores, metric) is not None
                ]
                if not base_vals:
                    continue
                baseline_avg = float(statistics.mean(base_vals))

                cand_vals = [
                    getattr(r.scores, metric)
                    for r in cand_runs
                    if getattr(r.scores, metric) is not None
                ]
                if not cand_vals:
                    continue
                candidate_avg = float(statistics.mean(cand_vals))

                threshold = self.thresholds.get(metric, 0.05)
                is_higher_better = metric in ("task_success", "guardrail_adherence")

                degraded_runs = 0
                total_runs = len(cand_vals)

                for val in cand_vals:
                    if is_higher_better:
                        if val < (baseline_avg - threshold):
                            degraded_runs += 1
                    else:
                        if val > (baseline_avg + threshold):
                            degraded_runs += 1

                is_regression = (
                    total_runs >= self.min_required_runs and degraded_runs == total_runs
                )

                if is_regression:
                    confidence = 1.0
                elif degraded_runs == 0:
                    confidence = 1.0
                else:
                    confidence = round(degraded_runs / total_runs, 2)

                delta = candidate_avg - baseline_avg

                finding = RegressionFinding(
                    metric=f"{scen_id}:{metric}",
                    baseline_value=round(baseline_avg, 4),
                    candidate_value=round(candidate_avg, 4),
                    delta=round(delta, 4),
                    is_regression=is_regression,
                    confidence=confidence,
                )
                findings.append(finding)

        return findings
