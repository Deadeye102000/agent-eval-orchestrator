from agent_eval_orchestrator.subagents.regression_analyst import RegressionAnalyst
from agent_eval_orchestrator.types import (
    GradedResult,
    RegressionFinding,
    ScoreBreakdown,
)


def helper_create_graded_results(
    scenario_id: str,
    scores_list: list[dict[str, float | None]],
) -> list[GradedResult]:
    results = []
    for s in scores_list:
        scores = ScoreBreakdown(
            task_success=s.get("task_success", 1.0),
            guardrail_adherence=s.get("guardrail_adherence", 1.0),
            latency_ms=s.get("latency_ms", 100.0),
            cost_usd=s.get("cost_usd", 0.001),
        )
        results.append(
            GradedResult(
                scenario_id=scenario_id,
                scores=scores,
                notes="Test result",
            )
        )
    return results


def test_regression_analyst_real_regression() -> None:
    analyst = RegressionAnalyst(thresholds={"task_success": 0.05})

    # Baseline: 3 runs at 1.0
    baseline_results = helper_create_graded_results(
        "scen-1",
        [
            {"task_success": 1.0},
            {"task_success": 1.0},
            {"task_success": 1.0},
        ],
    )

    # Candidate: 3 runs at 0.8 (drops 0.2 below baseline,
    # exceeding 0.05 threshold across ALL 3 runs)
    candidate_results = helper_create_graded_results(
        "scen-1",
        [
            {"task_success": 0.8},
            {"task_success": 0.8},
            {"task_success": 0.8},
        ],
    )

    findings = analyst.analyze(candidate_results, baseline_results)
    finding_map = {f.metric: f for f in findings}

    target = finding_map["scen-1:task_success"]
    assert isinstance(target, RegressionFinding)
    assert target.is_regression is True
    assert target.confidence == 1.0
    assert target.baseline_value == 1.0
    assert target.candidate_value == 0.8
    assert target.delta == -0.2


def test_regression_analyst_flaky_false_positive_not_flagged() -> None:
    analyst = RegressionAnalyst(thresholds={"task_success": 0.05})

    # Baseline: 3 runs at 1.0
    baseline_results = helper_create_graded_results(
        "scen-1",
        [
            {"task_success": 1.0},
            {"task_success": 1.0},
            {"task_success": 1.0},
        ],
    )

    # Candidate: Degrades in run 1 (0.8), but NOT in run 2 (1.0) and run 3 (1.0)
    candidate_results = helper_create_graded_results(
        "scen-1",
        [
            {"task_success": 0.8},
            {"task_success": 1.0},
            {"task_success": 1.0},
        ],
    )

    findings = analyst.analyze(candidate_results, baseline_results)
    finding_map = {f.metric: f for f in findings}

    target = finding_map["scen-1:task_success"]
    # MUST NOT be flagged as regression due to flakiness guard!
    assert target.is_regression is False
    assert target.confidence == 0.33  # Explicit confidence: 1 out of 3 runs degraded
    assert target.baseline_value == 1.0
    assert round(target.candidate_value, 2) == 0.93


def test_regression_analyst_clean_pass() -> None:
    analyst = RegressionAnalyst()

    # Baseline & Candidate match perfectly
    baseline_results = helper_create_graded_results(
        "scen-pass",
        [
            {"task_success": 1.0, "latency_ms": 100.0},
            {"task_success": 1.0, "latency_ms": 100.0},
            {"task_success": 1.0, "latency_ms": 100.0},
        ],
    )
    candidate_results = helper_create_graded_results(
        "scen-pass",
        [
            {"task_success": 1.0, "latency_ms": 100.0},
            {"task_success": 1.0, "latency_ms": 100.0},
            {"task_success": 1.0, "latency_ms": 100.0},
        ],
    )

    findings = analyst.analyze(candidate_results, baseline_results)

    for finding in findings:
        assert finding.is_regression is False
        assert finding.confidence == 1.0
        assert finding.delta == 0.0


def test_regression_analyst_latency_regression() -> None:
    analyst = RegressionAnalyst(thresholds={"latency_ms": 50.0})

    # Baseline latency ~ 100ms
    baseline_results = helper_create_graded_results(
        "scen-perf",
        [
            {"latency_ms": 100.0},
            {"latency_ms": 105.0},
            {"latency_ms": 95.0},
        ],
    )
    # Candidate latency ~ 300ms across all 3 runs (> 100 + 50 threshold)
    candidate_results = helper_create_graded_results(
        "scen-perf",
        [
            {"latency_ms": 300.0},
            {"latency_ms": 310.0},
            {"latency_ms": 290.0},
        ],
    )

    findings = analyst.analyze(candidate_results, baseline_results)
    finding_map = {f.metric: f for f in findings}

    latency_finding = finding_map["scen-perf:latency_ms"]
    assert latency_finding.is_regression is True
    assert latency_finding.confidence == 1.0
    assert latency_finding.delta > 150.0
