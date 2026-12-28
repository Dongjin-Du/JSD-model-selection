"""Independent validation of scalar predictive distributions (Eqs. 14–17)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import log
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .core import ModelCallable, consistency
from .decision import Evidence
from .divergence import _vector


@dataclass(frozen=True)
class Validation:
    observed: np.ndarray
    predicted: np.ndarray
    probabilities: np.ndarray

    @property
    def reliability(self) -> float:
        """Mean probability assigned to the open observation tolerance band."""
        return float(self.probabilities.mean())

    @property
    def sse(self) -> float:
        return float(np.sum((self.observed - self.predicted) ** 2))

    def criteria(self, parameters: int) -> dict[str, float]:
        """Paper conventions for corrected AIC, BIC and mixture MDL.

        p includes the intercept. Use an overall regression F with p-1 and
        n-p degrees of freedom in Case I. Logs are natural. These values
        depend on fit too, so they are separate from the pure parameter cost.
        """
        n, p = len(self.observed), parameters
        if not isinstance(p, (int, np.integer)) or p < 2 or n <= p + 1:
            raise ValueError("criteria require p >= 2 including intercept and n > p + 1")
        sse = self.sse
        if not np.isfinite(sse) or sse <= 0:
            raise ValueError("criteria require positive finite SSE")
        fit = n * log(sse)
        sst = np.sum((self.observed - self.observed.mean()) ** 2)
        r2 = 1 - sse / sst if sst > 0 else -np.inf
        if r2 > p / n:
            f = ((sst - sse) / (p - 1)) / (sse / (n - p))
            mdl = n * log(sse / (n - p)) + p * log(f) + log(n)
        else:
            norm2 = float(self.predicted @ self.predicted)
            if norm2 == 0:
                raise ValueError("case II MDL needs a nonzero prediction vector")
            mdl = n * log(norm2 / n) + log(n)
        return {
            "aicc": fit + 2 * p + 2 * p * (p + 1) / (n - p - 1),
            "bic": fit + p * log(n),
            "mdl": mdl,
        }


def _prediction(output: Any, low: float, high: float) -> tuple[float, float]:
    if hasattr(output, "cdf"):
        # Eq. 14 uses strict inequalities, including for discrete distributions.
        upper = np.nextafter(high, -np.inf) if hasattr(output, "pmf") else high
        if high == low:
            mass = 0.0
        elif hasattr(output, "sf") and output.cdf(low) > 0.5:
            mass = output.sf(low) - output.sf(upper)
        else:
            mass = output.cdf(upper) - output.cdf(low)
        return float(output.mean()), float(mass)
    draws = _vector(output, "predictive draws")
    return float(draws.mean()), float(np.mean((low < draws) & (draws < high)))


def validate(
    model: ModelCallable,
    inputs: Iterable,
    observations: ArrayLike,
    *,
    rtol: float = 0.10,
    atol: float = 0.0,
) -> Validation:
    """Evaluate held-out predictions with radius atol + rtol * abs(y).

    Pass observations on the same scale as the model. At y=0 use positive
    atol if a nonempty band is required. Use only held-out observations.
    """
    if not np.isfinite([rtol, atol]).all() or min(rtol, atol) < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    y = _vector(observations, "observations")
    xs = tuple(inputs)
    if len(xs) != len(y):
        raise ValueError("inputs and observations must have equal lengths")
    radii = atol + rtol * np.abs(y)
    pred, probs = np.asarray(
        [_prediction(model(x), t - r, t + r) for x, t, r in zip(xs, y, radii, strict=True)]
    ).T
    if not np.isfinite(pred).all() or not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("invalid predictive mean or probability")
    return Validation(y.copy(), pred, probs)


def evaluate_models(
    models: Mapping[str, ModelCallable],
    *,
    costs: Mapping[str, float],
    validation_inputs: Iterable,
    observations: ArrayLike,
    reference_input: Any,
    input_samples: Iterable,
    rtol: float = 0.1,
    atol: float = 0.0,
    n_grid: int = 1000,
    bins: int = 100,
) -> dict[str, Evidence]:
    """Build decision evidence with common held-out cases and operating inputs."""
    if not models or models.keys() != costs.keys():
        raise ValueError("models and costs must have the same nonempty label set")
    valid, operating = tuple(validation_inputs), tuple(input_samples)
    result = {}
    for label, model in models.items():
        v = validate(model, valid, observations, rtol=rtol, atol=atol)
        js = consistency(model, reference_input, operating, n_grid=n_grid, bins=bins)
        result[label] = Evidence.from_result(v.reliability, costs[label], js)
    return result
