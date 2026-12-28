"""A post-publication weighted decision rule, separate from paper screening."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, hypot, isclose, isfinite
from typing import NamedTuple

from .core import ConsistencyResult
from .divergence import LOG2


class Weights(NamedTuple):
    """Relative priorities in accuracy, complexity and robustness order."""

    accuracy: float = 1.0
    complexity: float = 1.0
    robustness: float = 1.0

    def normalized(self) -> Weights:
        if not all(isfinite(w) and w >= 0 for w in self) or max(self) == 0:
            raise ValueError("weights must be finite, nonnegative and not all zero")
        ratios = [float(w) / float(max(self)) for w in self]
        return Weights(*(r / fsum(ratios) for r in ratios))


class Utilities(NamedTuple):
    """Higher is better for every component."""

    accuracy: float
    simplicity: float
    robustness: float


@dataclass(frozen=True)
class Evidence:
    """Measured validation score, cost, mean JSD and population SD of JSD."""

    accuracy: float
    complexity: float
    jsd_mean: float
    jsd_std: float

    def __post_init__(self):
        if not 0 <= self.accuracy <= 1:
            raise ValueError("accuracy must be in [0, 1]")
        if not isfinite(self.complexity) or self.complexity < 0:
            raise ValueError("complexity must be a finite nonnegative cost")
        if not 0 <= self.jsd_mean <= LOG2 or not 0 <= self.jsd_std <= LOG2 / 2:
            raise ValueError("JSD moments must be based on divergences in nats")
        # For X in [0, L], Var(X) <= E[X] (L - E[X]).
        if self.jsd_std**2 > self.jsd_mean * (LOG2 - self.jsd_mean) + 1e-12:
            raise ValueError("JSD moments incompatible with [0, ln(2)]")

    @classmethod
    def from_result(
        cls, accuracy: float, complexity: float, result: ConsistencyResult
    ) -> Evidence:
        return cls(accuracy, complexity, result.mean, result.std)

    def utilities(self, complexity_scale: float = 1.0) -> Utilities:
        """Use a fixed cost giving half credit, and the RMS divergence in nats."""
        if not isfinite(complexity_scale) or complexity_scale <= 0:
            raise ValueError("complexity_scale must be finite and positive")
        simple = 1 / (1 + float(self.complexity) / float(complexity_scale))
        robust = max(0.0, 1 - hypot(self.jsd_mean, self.jsd_std) / LOG2)
        return Utilities(float(self.accuracy), simple, robust)


@dataclass(frozen=True)
class RankedModel:
    label: str
    evidence: Evidence
    utilities: Utilities
    contributions: Utilities

    @property
    def score(self) -> float:
        return fsum(self.contributions)


@dataclass(frozen=True)
class Ranking:
    """Descending totals. Exact or numerically tied winners share first place."""

    models: tuple[RankedModel, ...]
    weights: Weights
    complexity_scale: float
    min_accuracy: float
    excluded: tuple[str, ...]

    @property
    def winners(self) -> tuple[str, ...]:
        return tuple(
            m.label
            for m in self.models
            if isclose(m.score, self.models[0].score, rel_tol=0, abs_tol=1e-12)
        )

    def summary(self) -> str:
        width = max(6, max(len(m.label) for m in self.models))
        lines = [
            f"{'Model':<{width}}  Accuracy  Simplicity  Robustness   Total",
            *[
                f"{m.label:<{width}}  {m.contributions.accuracy:8.4f}  {m.contributions.simplicity:10.4f}  {m.contributions.robustness:10.4f}  {m.score:6.4f}"
                for m in self.models
            ],
        ]
        if self.excluded:
            lines.append("Below accuracy threshold — " + ", ".join(self.excluded))
        return "\n".join(lines)


def rank_models(
    evidence: Mapping[str, Evidence],
    weights: Sequence[float] = Weights(),
    *,
    complexity_scale: float = 1.0,
    min_accuracy: float = 0.0,
) -> Ranking:
    """Compute a normalized weighted arithmetic mean of three utilities.

    Set complexity_scale *before* comparison in the same units as complexity.
    Inputs can be prepared once and rescored under different weights without
    refitting, drawing new samples or recomputing JSD.
    """
    if not evidence:
        raise ValueError("evidence must include at least one model")
    if len(weights) != 3:
        raise ValueError("weights must contain exactly three numbers")
    if not 0 <= min_accuracy <= 1:
        raise ValueError("min_accuracy must be in [0, 1]")
    w = Weights(*weights).normalized()
    rows, excluded = [], []
    for name, obs in evidence.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("model labels must be nonempty strings")
        u = obs.utilities(complexity_scale)
        if obs.accuracy < min_accuracy:
            excluded.append(name)
            continue
        parts = Utilities(*(a * b for a, b in zip(w, u, strict=True)))
        rows.append(RankedModel(name, obs, u, parts))
    if not rows:
        raise ValueError("no candidate meets min_accuracy")
    rows.sort(key=lambda r: (-r.score, r.label))
    return Ranking(tuple(rows), w, complexity_scale, min_accuracy, tuple(excluded))


def consistency_front(evidence: Mapping[str, Evidence]) -> tuple[str, ...]:
    """Return all nondominated (mean, SD) pairs after caller-defined screening.

    A joint minimum wins when one exists. Otherwise report the trade-off
    without silently introducing a weighting convention.
    """
    if not evidence:
        raise ValueError("evidence cannot be empty")

    def dominates(a, b):
        return (
            a.jsd_mean <= b.jsd_mean
            and a.jsd_std <= b.jsd_std
            and (a.jsd_mean < b.jsd_mean or a.jsd_std < b.jsd_std)
        )

    return tuple(
        k for k, v in evidence.items() if not any(dominates(x, v) for x in evidence.values())
    )


def weight_sweep(
    evidence: Mapping[str, Evidence],
    *,
    steps: int = 20,
    complexity_scale: float = 1.0,
    min_accuracy: float = 0.0,
) -> list[Ranking]:
    """Enumerate a triangular grid of priority mixtures, including pure criteria."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    return [
        rank_models(
            evidence,
            (i, j, steps - i - j),
            complexity_scale=complexity_scale,
            min_accuracy=min_accuracy,
        )
        for i in range(steps + 1)
        for j in range(steps - i + 1)
    ]
