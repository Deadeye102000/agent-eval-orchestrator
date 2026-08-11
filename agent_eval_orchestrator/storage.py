"""Baseline storage module for persistent evaluation results."""

import json
from pathlib import Path
from typing import Any

from agent_eval_orchestrator.types import GradedResult


class BaselineStore:
    """Manages persistent baseline evaluation results storage.

    Baselines are written ONLY when explicitly promoted.
    """

    def __init__(self, storage_path: str | Path) -> None:
        self.storage_path = Path(storage_path)

    def load(self) -> list[GradedResult]:
        """Load stored baseline graded results."""
        if not self.storage_path.exists():
            return []

        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data: list[dict[str, Any]] = json.load(f)
            return [GradedResult.model_validate(item) for item in data]
        except Exception:
            return []

    def promote(self, graded_results: list[GradedResult]) -> None:
        """Promote candidate graded results to be the new stored baseline."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = [res.model_dump() for res in graded_results]
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(serialized, f, indent=2)
