"""Unified deterministic solver facade.

`generic-rules` is the default mode and should be used for normal execution.
`benchmark-aware` remains available only for explicit debugging/ablation.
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
        mode: str = "generic-rules",
    ):
        self.mode = (mode or "generic-rules").strip().lower()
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
