# 🚀 Agent Eval Orchestrator

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/Orchestrator-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![deepagents](https://img.shields.io/badge/Sub--Agents-deepagents-purple.svg)](https://github.com/langchain-ai/deepagents)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linting: Ruff](https://img.shields.io/badge/linting-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade evaluation orchestrator for Large Language Model (LLM) agents, built with **LangGraph** explicit state graph orchestration and **`deepagents`** sub-agent planning.

Designed to prevent flaky build blockages and detect genuine agent performance regressions prior to production deployment.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture & Workflow](#-architecture--workflow)
- [Flakiness Guard Architecture](#-flakiness-guard-architecture)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [CLI Quick Start](#-cli-quick-start)
  - [Command Reference](#command-reference)
  - [Sample Evaluation Output](#sample-evaluation-output)
- [Python API Usage](#-python-api-usage)
- [Testing & Code Quality](#-testing--code-quality)
- [Contributing](#-contributing)
- [License](#-license)

---

## 💡 Overview

Evaluating LLM-based autonomous agents in continuous integration (CI) pipelines poses unique challenges: LLM outputs exhibit non-deterministic variance, latency fluctuations, and transient failures. Evaluating an agent scenario with a single execution run often causes **flaky false positives**, wrongfully blocking software deployments.

**Agent Eval Orchestrator** solves this problem by enforcing a multi-run evaluation pipeline governed by an explicit **LangGraph** `StateGraph`. The orchestrator isolates task execution by delegating every pipeline stage to a specialized **`deepagents` sub-agent** operating within explicit domain boundaries.

---

## ✨ Key Features

- **🕸️ LangGraph Orchestration**: Explicit `StateGraph` state transitions guarantee fully deterministic pipeline execution and complete state traceability.
- **🤖 `deepagents` Sub-Agent Isolation**: Pipeline nodes never execute raw domain logic directly; tasks are executed by specialized sub-agents (`ScenarioRunner`, `Grader`, and `RegressionAnalyst`) with scoped tools.
- **🛡️ Flakiness Guard Guardrails**: Evaluates every scenario **3 times** per evaluation cycle. Regressions are flagged **only** if performance degrades across all 3 independent runs.
- **🔒 Safe Stored Baseline & Promotion Policy**: Baseline score files on disk are updated **only** when `--promote` is flagged and zero regressions are detected.
- **📊 Comprehensive Evidence Trail**: Generates audit-ready verdict reports documenting sub-agent execution traces, transcript scores, metric deltas, and flakiness confidence ratings.
- **💻 CLI & Python API**: Feature-complete Typer CLI interface alongside a clean Python programmatic API.

---

## 🏗️ Architecture & Workflow

The evaluation pipeline operates as a directed workflow graph. State is passed immutably between nodes while sub-agents execute domain specific tasks inside isolated execution boundaries.

```mermaid
graph TD
    START([START: EvalPipelineState]) --> Node1[Node 1: run_scenarios]
    
    subgraph SubAgent1 [ScenarioRunner Boundary]
        Node1 -->|Spawn Sub-Agent| SA1[ScenarioRunner Sub-Agent]
        SA1 -->|Execute Scoped Tool| Tool1[run_scenarios_tool]
    end

    Tool1 --> Node2[Node 2: grade]

    subgraph SubAgent2 [Grader Boundary]
        Node2 -->|Spawn Sub-Agent| SA2[Grader Sub-Agent]
        SA2 -->|Execute Scoped Tool| Tool2[grade_transcripts_tool]
    end

    Tool2 --> Node3[Node 3: analyze_regression]

    subgraph SubAgent3 [RegressionAnalyst Boundary]
        Node3 -->|Spawn Sub-Agent| SA3[RegressionAnalyst Sub-Agent]
        SA3 -->|Execute Scoped Tool| Tool3[analyze_regression_tool]
    end

    Tool3 --> Node4[Node 4: synthesize_verdict]
    Node4 --> END([END: Final Verdict Report])

    style START fill:#2563eb,color:#fff,stroke:#1d4ed8
    style END fill:#16a34a,color:#fff,stroke:#15803d
    style Node1 fill:#f59e0b,color:#fff,stroke:#d97706
    style Node2 fill:#f59e0b,color:#fff,stroke:#d97706
    style Node3 fill:#f59e0b,color:#fff,stroke:#d97706
    style Node4 fill:#f59e0b,color:#fff,stroke:#d97706
```

### Pipeline Execution Stages

1. **`run_scenarios` (`ScenarioRunner`)**: Invokes candidate agent across evaluation scenarios 3x to capture performance transcripts, latency, cost, and token usage.
2. **`grade` (`Grader`)**: Evaluates transcripts against task success heuristics, guardrail adherence criteria, execution latency, and financial costs.
3. **`analyze_regression` (`RegressionAnalyst`)**: Compares candidate scores against stored baseline benchmarks, applying the Flakiness Guard rule.
4. **`synthesize_verdict`**: Assembles an auditable evaluation report containing findings, metric deltas, and promotion eligibility status.

---

## 🛡️ Flakiness Guard Architecture

Transient drops in score due to LLM sampling temperature or network jitter should not break your deployment pipeline. The **Flakiness Guard** guarantees high precision regression testing:

1. **3x Repeated Scenario Runs**: `ScenarioRunner` executes each scenario 3 times per evaluation run.
2. **Strict Consistency Rule**: `RegressionAnalyst` flags a regression (`is_regression: true`) **only when a metric degrades beyond tolerance across ALL 3 repeated runs**.
3. **Confidence Scoring**: If degradation is observed in 1 or 2 runs out of 3, the metric is classified as `is_regression: false` (Flaky/Pass) with a confidence rating (e.g. `0.33` or `0.67`), providing visibility into unstable test cases without blocking promotion.

$$\text{Confidence} = \frac{\text{Degraded Runs Count}}{\text{Total Runs (3)}}$$

---

## 📁 Repository Structure

```text
agent-eval-orchestrator/
├── agent_eval_orchestrator/          # Main package directory
│   ├── __init__.py                   # Package exports
│   ├── cli.py                        # Typer CLI entrypoint
│   ├── types.py                      # Pydantic v2 domain schemas & protocols
│   ├── storage.py                    # Stored baseline file manager
│   ├── orchestrator/                 # LangGraph pipeline engine
│   │   ├── __init__.py
│   │   ├── pipeline.py               # LangGraph StateGraph builder
│   │   ├── state.py                  # EvalPipelineState schema
│   │   ├── subagents.py              # Sub-agent factory logic
│   │   └── tools.py                  # Scoped tools for sub-agents
│   └── subagents/                    # Specialized sub-agent modules
│       ├── __init__.py
│       ├── scenario_runner.py        # ScenarioRunner agent implementation
│       ├── grader.py                 # Grader agent implementation
│       └── regression_analyst.py     # RegressionAnalyst agent implementation
├── tests/                            # Test suite
│   ├── test_cli_and_storage.py       # CLI and BaselineStore tests
│   ├── test_grader.py                # Grader sub-agent tests
│   ├── test_integration_pipeline.py  # End-to-end LangGraph pipeline tests
│   ├── test_regression_analyst.py    # RegressionAnalyst tests
│   ├── test_scenario_runner.py       # ScenarioRunner tests
│   └── test_types.py                 # Pydantic model validation tests
├── .gitignore                        # Git exclusion rules
├── pyproject.toml                    # Poetry dependencies and tools config
├── poetry.lock                       # Locked dependency graph
├── requirements.txt                  # Standalone pip requirements fallback
└── README.md                         # Project documentation
```

---

## ⚙️ Getting Started

### Prerequisites

- **Python**: `>= 3.11`
- **Poetry**: `>= 1.8.0` (Recommended) or standard `pip`

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-org/agent-eval-orchestrator.git
   cd agent-eval-orchestrator
   ```

2. **Install dependencies via Poetry**:
   ```bash
   poetry install
   ```

3. **Activate the virtual environment**:
   ```bash
   poetry shell
   # or source $(poetry env info --path)/bin/activate
   ```

---

## 💻 CLI Quick Start

The package installs the `eval-orchestrator` executable command.

### Command Reference

```bash
# Print version
eval-orchestrator version

# Run evaluation pipeline
eval-orchestrator run \
  --candidate candidate_agent.json \
  --scenarios fixtures/scenarios.json \
  --baseline storage/baseline.json \
  --promote \
  --out outputs/verdict_report.txt
```

### Options

| Flag | Short | Type | Required | Description |
|---|---|---|---|---|
| `--candidate` | `-c` | `Path` | **Yes** | Path to candidate agent module or specification file |
| `--scenarios` | `-s` | `Path` | **Yes** | Path to JSON file containing list of `EvalScenarios` |
| `--baseline` | `-b` | `Path` | **Yes** | Path to baseline JSON storage file |
| `--promote` | - | `bool` | No | Automatically promote candidate to baseline if zero regressions detected |
| `--out` | `-o` | `Path` | No | Output file path to write text verdict report |

### Sample Evaluation Output

```text
Loading scenarios from: fixtures/scenarios.json
Loaded 1 stored baseline graded results.
Executing evaluation pipeline graph...

=== EVALUATION VERDICT: FAILED (REGRESSION DETECTED) ===

1. Sub-Agent Delegation Evidence:
   - Spawned Sub-Agents: ['scenario_runner', 'grader', 'regression_analyst']
   - ScenarioRunner Trace: 3 transcripts produced.
   - Grader Trace: 3 transcripts scored.
   - RegressionAnalyst Trace: 4 metrics analyzed.

2. Detailed Sub-Agent Findings:
   - [Grader] Scenario 'scen-001': task_success=0.60, guardrails=1.00, latency=45.0ms, cost=$0.0008
   - [Grader] Scenario 'scen-001': task_success=0.60, guardrails=1.00, latency=45.0ms, cost=$0.0008
   - [Grader] Scenario 'scen-001': task_success=0.60, guardrails=1.00, latency=45.0ms, cost=$0.0008

3. Regression Findings & Flakiness Verification:
   - [RegressionAnalyst] Metric 'scen-001:task_success': baseline=1.0, candidate=0.6, delta=-0.4, status=REGRESSION, confidence=1.0
   - [RegressionAnalyst] Metric 'scen-001:guardrail_adherence': baseline=1.0, candidate=1.0, delta=0.0, status=NO REGRESSION (FLAKY/PASS), confidence=1.0
   - [RegressionAnalyst] Metric 'scen-001:latency_ms': baseline=45.0, candidate=45.0, delta=0.0, status=NO REGRESSION (FLAKY/PASS), confidence=1.0
   - [RegressionAnalyst] Metric 'scen-001:cost_usd': baseline=0.0008, candidate=0.0008, delta=0.0, status=NO REGRESSION (FLAKY/PASS), confidence=1.0

PROMOTION BLOCKED: Regressions detected! Candidate not promoted to baseline.
```

---

## 🐍 Python API Usage

You can also import and run the evaluation pipeline directly inside Python scripts:

```python
import asyncio
from agent_eval_orchestrator.orchestrator.pipeline import create_eval_pipeline
from agent_eval_orchestrator.storage import BaselineStore
from agent_eval_orchestrator.types import EvalScenario

async def main():
    # 1. Define evaluation scenarios
    scenarios = [
        EvalScenario(
            id="scen-001",
            input={"prompt": "Summarize customer feedback"},
            expected_behavior_description="Concise summary under 100 words",
        )
    ]

    # 2. Load stored baseline
    store = BaselineStore("storage/baseline.json")
    baseline_results = store.load()

    # 3. Create & execute LangGraph pipeline
    pipeline = create_eval_pipeline()
    final_state = await pipeline.ainvoke({
        "scenarios": scenarios,
        "target_agent": my_candidate_agent_instance,
        "baseline_results": baseline_results,
    })

    print(final_state["final_verdict"])

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 🧪 Testing & Code Quality

The repository includes a comprehensive `pytest` test suite covering type models, storage persistence, individual sub-agents, CLI routines, and end-to-end LangGraph pipeline execution.

### Run Unit & Integration Tests

```bash
poetry run pytest
```

### Run Linter & Formatter

```bash
# Check code style with Ruff
poetry run ruff check .

# Check code formatting with Black
poetry run black --check .
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository and create a feature branch (`git checkout -b feature/amazing-feature`).
2. Ensure all tests pass (`poetry run pytest`).
3. Maintain formatting standards (`ruff check .` & `black --check .`).
4. Commit your changes using descriptive commit messages.
5. Push to your branch and open a Pull Request.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
