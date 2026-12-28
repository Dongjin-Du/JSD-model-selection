"""Consistency under a common intended-use input distribution."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .divergence import jsd_distributions, jsd_samples

ModelCallable = Callable[[Any], Any]


@dataclass
class ConsistencyResult:
    """Operating-condition JSDs and population moments (ddof=0)."""

    jsd_samples: np.ndarray
    mean: float
    variance: float
    std: float
    input_samples: Any
    reference_input: Any

    @property
    def js_distances(self) -> np.ndarray:
        """Square roots of individual divergences, in the convention of SciPy."""
        return np.sqrt(self.jsd_samples)

    def percentile(self, q: float | Sequence[float]) -> np.ndarray | float:
        return np.percentile(self.jsd_samples, q)

    def summary(self) -> str:
        low, high = self.percentile([5, 95])
        return (
            f"ConsistencyResult (n={len(self.jsd_samples)})\n"
            f"  mean JSD = {self.mean:.6f}\n  std JSD = {self.std:.6f}\n"
            f"  var JSD = {self.variance:.6f}\n  5th–95th = [{low:.6f}, {high:.6f}]"
        )


def consistency(
    model: ModelCallable,
    reference_input: Any,
    input_samples: Iterable,
    *,
    n_grid: int = 1000,
    eps: float = 1e-300,
    bins: int = 100,
) -> ConsistencyResult:
    """Evaluate one probabilistic model on each supplied input (Eqs. 18–21).

    Return either a distribution at every input or a vector of predictive
    draws at every input. Draws are compared via shared histogram bins.
    """
    if isinstance(input_samples, np.ndarray) and input_samples.ndim not in (1, 2):
        raise ValueError("input_samples must be a 1-D or 2-D array")
    xs = (
        input_samples
        if isinstance(input_samples, (np.ndarray, list, tuple))
        else tuple(input_samples)
    )
    if len(xs) == 0:
        raise ValueError("input_samples must contain at least one element")
    reference = model(reference_input)
    if hasattr(reference, "cdf") or hasattr(reference, "pdf"):
        values = [jsd_distributions(reference, model(x), n_grid=n_grid, eps=eps) for x in xs]
    else:
        values = [jsd_samples(reference, model(x), bins=bins) for x in xs]
    js = np.array(values)
    return ConsistencyResult(
        js, float(js.mean()), float(js.var()), float(js.std()), xs, reference_input
    )
