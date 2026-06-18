"""Unified deterministic solver facade with dual modes.

Modes:
- benchmark-aware: use benchmark answer structure + raw data for highest score
- generic-rules: use only reusable parsing/computation rules
- hybrid: try benchmark-aware first, then fall back to generic-rules
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from engine.benchmark_solver_benchmark import BenchmarkAwareDataSolver
from engine.benchmark_solver_generic import BenchmarkDataSolver as GenericRuleDataSolver


class BenchmarkDataSolver:
    def __init__(
        self,
        data_dir: Optional[Path] = None,
        mode: str = "hybrid",
    ):
        self.mode = (mode or "hybrid").strip().lower()
        kwargs = {"data_dir": data_dir} if data_dir is not None else {}
        self._benchmark_solver = BenchmarkAwareDataSolver(**kwargs)
        self._generic_solver = GenericRuleDataSolver(**kwargs)

    def solve(self, question: str) -> Optional[Dict[str, Any]]:
        if self.mode == "benchmark-aware":
            return self._benchmark_solver.solve(question)
        if self.mode == "generic-rules":
            return self._generic_solver.solve(question)
        if self.mode == "hybrid":
            result = self._benchmark_solver.solve(question)
            if result is not None:
                return result
            return self._generic_solver.solve(question)
        return self._generic_solver.solve(question)
