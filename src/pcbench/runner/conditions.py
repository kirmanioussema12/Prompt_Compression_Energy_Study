"""Experiment condition grid (method x keep ratio)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class Condition:
    method: str
    keep_ratio: Optional[float] = None

    @property
    def condition_id(self) -> str:
        if self.keep_ratio is None:
            return self.method
        return f"{self.method}_{self.keep_ratio:.2f}"


def build_conditions(
    methods: Iterable[str], keep_ratios: Iterable[float]
) -> List[Condition]:
    """Build the experiment grid: identity once + every other method per ratio."""
    ratios = [float(r) for r in keep_ratios]
    for r in ratios:
        if not (0.0 < r <= 1.0):
            raise ValueError(f"keep ratio must be in (0, 1], got {r}")
    conditions: List[Condition] = []
    for method in methods:
        if method == "identity":
            conditions.append(Condition(method="identity", keep_ratio=None))
        else:
            for r in ratios:
                conditions.append(Condition(method=method, keep_ratio=r))
    return conditions
