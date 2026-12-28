"""Held-out scoring for arbitrary predictive laws and scalar regression diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import log
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .core import _UNSET, ModelCallable, bind, consistency
from .decision import Evidence
from .divergence import _vector, categorical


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


def _interval_probability(output: Any, low: float, high: float) -> float:
    # Eq. 14 uses strict inequalities, including for discrete distributions.
    upper = np.nextafter(high, -np.inf) if hasattr(output, "pmf") else high
    if high == low:
        mass = 0.0
    elif hasattr(output, "sf") and output.cdf(low) > 0.5:
        mass = output.sf(low) - output.sf(upper)
    else:
        mass = output.cdf(upper) - output.cdf(low)
    return float(mass)


def _prediction(output: Any, low: float, high: float) -> tuple[float, float]:
    if hasattr(output, "cdf"):
        return float(output.mean()), _interval_probability(output, low, high)
    draws = _vector(output, "predictive draws")
    return float(draws.mean()), float(np.mean((low < draws) & (draws < high)))


def validate(
    model: Callable[..., Any],
    inputs: Iterable,
    observations: ArrayLike,
    *,
    theta: Any = _UNSET,
    rtol: float = 0.10,
    atol: float = 0.0,
) -> Validation:
    """Evaluate held-out predictions with radius atol + rtol * abs(y).

    Pass observations on the same scale as the model. At y=0 use positive
    atol if a nonempty band is required. Use only held-out observations.
    """
    if not np.isfinite([rtol, atol]).all() or min(rtol, atol) < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    predict = bind(model, theta)
    y = _vector(observations, "observations")
    xs = tuple(inputs)
    if len(xs) != len(y):
        raise ValueError("inputs and observations must have equal lengths")
    radii = atol + rtol * np.abs(y)
    pred, probs = np.asarray(
        [_prediction(predict(x), t - r, t + r) for x, t, r in zip(xs, y, radii, strict=True)]
    ).T
    if not np.isfinite(pred).all() or not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("invalid predictive mean or probability")
    return Validation(y.copy(), pred, probs)


def brier_utility(law: Mapping, outcome: Any) -> float:
    """One minus half the multiclass Brier loss, including unseen classes."""
    probs = categorical(list(law.values()), law.keys())
    loss = sum((v - float(k == outcome)) ** 2 for k, v in probs.items())
    if outcome not in probs:
        loss += 1
    return max(0.0, 1 - loss / 2)


def _default_score(law: Any, y: Any, rtol: float, atol: float) -> float:
    if isinstance(law, Mapping):
        return brier_utility(law, y)
    obs = np.asarray(y, dtype=float)
    if not np.isfinite(obs).all():
        raise ValueError("observations must be finite")
    radius = atol + rtol * np.abs(obs)
    if hasattr(law, "cdf") and obs.ndim == 0:
        low, high = float(obs - radius), float(obs + radius)
        return _interval_probability(law, low, high)
    if hasattr(law, "pdf") or hasattr(law, "logpdf"):
        raise ValueError("provide score= for this law, e.g. a joint event probability")
    try:
        draws = np.asarray(law, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("provide score= for custom predictions") from exc
    if (
        draws.ndim != obs.ndim + 1
        or draws.shape[1:] != obs.shape
        or not draws.size
        or not np.isfinite(draws).all()
    ):
        raise ValueError(
            "expected finite predictive draws with the observation shape, or pass score="
        )
    inside = (obs - radius < draws) & (draws < obs + radius)
    return float(inside.reshape(len(draws), -1).all(axis=1).mean())


def predictive_accuracy(
    model: Callable[..., Any],
    inputs: Iterable,
    observations: Iterable,
    *,
    theta: Any = _UNSET,
    score: Callable[[Any, Any], float] | None = None,
    rtol: float = 0.1,
    atol: float = 0.0,
) -> float:
    """Average a bounded per-case utility on held-out predictions.

    score(law, observed) may use arbitrary event types. Built-ins use tolerance
    probability for scalar laws or draws, and Brier utility for class mappings.
    """
    if not np.isfinite([rtol, atol]).all() or min(rtol, atol) < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    predict = bind(model, theta)
    xs, ys = tuple(inputs), tuple(observations)
    if not xs or len(xs) != len(ys):
        raise ValueError("inputs and observations must have equal nonzero lengths")
    scores = []
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        law = predict(x)
        value = _default_score(law, y, rtol, atol) if score is None else score(law, y)
        if np.ndim(value) != 0 or not 0 <= float(value) <= 1:
            raise ValueError(f"score must return a scalar in [0, 1] at observation {i}")
        scores.append(float(value))
    return float(np.mean(scores))


def evaluate_models(
    models: Mapping[str, ModelCallable],
    *,
    costs: Mapping[str, float],
    validation_inputs: Iterable,
    observations: Iterable,
    reference_input: Any,
    input_samples: Iterable,
    score: Callable[[Any, Any], float] | None = None,
    divergence: Callable[[Any, Any], float] | None = None,
    rtol: float = 0.1,
    atol: float = 0.0,
    n_grid: int = 1000,
    bins: int = 100,
) -> dict[str, Evidence]:
    """Evaluate any named predictors on the same held-out cases and operating inputs.

    Bind each f(x, theta) with bind(f, theta). A score callback measures
    agreement with an observation. A divergence callback compares two laws.
    Use the same outcome meaning and validation utility for all candidates.
    """
    if not models or models.keys() != costs.keys():
        raise ValueError("models and costs must have the same nonempty label set")
    valid, observed, operating = (
        tuple(validation_inputs),
        tuple(observations),
        tuple(input_samples),
    )
    result = {}
    for label, model in models.items():
        accuracy = predictive_accuracy(
            model, valid, observed, score=score, rtol=rtol, atol=atol
        )
        js = consistency(
            model, reference_input, operating, n_grid=n_grid, bins=bins, divergence=divergence
        )
        result[label] = Evidence.from_result(accuracy, costs[label], js)
    return result
