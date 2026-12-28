"""Consistency under a common intended-use input distribution."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from .divergence import LOG2, predictive_jsd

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


_UNSET = object()


def bind(
    model: Callable[..., Any],
    theta: Any = _UNSET,
    *,
    transform: Callable[[Any], Any] | None = None,
) -> ModelCallable:
    """Bind a fixed parameter object and optionally convert each prediction.

    No signature inspection, coercion or fitting. Explicit None is a valid
    parameter. Omit theta to adapt an existing one-argument callable.
    """

    def predict(x):
        law = model(x) if theta is _UNSET else model(x, theta)
        return law if transform is None else transform(law)

    return predict


def consistency(
    model: Callable[..., Any],
    reference_input: Any,
    input_samples: Iterable,
    *,
    theta: Any = _UNSET,
    divergence: Callable[[Any, Any], float] | None = None,
    n_grid: int = 1000,
    eps: float = 1e-300,
    bins: int = 100,
) -> ConsistencyResult:
    """Compare f(reference_input, theta) against f(x, theta) for each supplied x.

    Omit theta for a fitted f(x). A divergence callback receives two model
    outputs directly and must compute JSD in nats. Default handling covers
    scalar laws, joint densities, labeled class masses and predictive draws.
    """
    if isinstance(input_samples, np.ndarray) and input_samples.ndim == 0:
        raise ValueError("input_samples must have a sample axis")
    xs = (
        input_samples
        if isinstance(input_samples, (np.ndarray, list, tuple))
        else tuple(input_samples)
    )
    if not len(xs):
        raise ValueError("input_samples must contain at least one element")
    predict = bind(model, theta)
    ref = predict(reference_input)
    compare = (
        divergence
        if divergence is not None
        else partial(predictive_jsd, n_grid=n_grid, eps=eps, bins=bins)
    )
    js = np.empty(len(xs))
    for i, x in enumerate(xs):
        result = compare(ref, predict(x))
        if np.ndim(result) != 0 or not 0 <= float(result) <= LOG2 + 1e-12:
            raise ValueError(
                f"divergence must return scalar JSD in nats in [0, ln(2)] at input {i}"
            )
        js[i] = min(float(result), LOG2)
    return ConsistencyResult(
        js, float(js.mean()), float(js.var()), float(js.std()), xs, reference_input
    )
