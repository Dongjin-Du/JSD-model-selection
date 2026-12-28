"""Rank model-factory candidates by mean or worst-case JSD on shared inputs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .core import ConsistencyResult, consistency

__all__ = ["ModelCandidate", "SelectionResult", "select_model"]


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class ModelCandidate:
    """One entry in the model selection race.

    Attributes
    ----------
    params : dict
        The parameter dict used to instantiate this candidate via
        ``model_factory(**params)``.
    label : str
        Human-readable name.  Auto-generated from *params* if not given.
    consistency_result : ConsistencyResult
        Full JSD distribution for this candidate (set after fitting).
    score : float
        Scalar selection score (mean or max JSD, depending on criterion).
    rank : int
        Rank among all candidates (1 = best = lowest score).
    """

    params: dict
    label: str
    consistency_result: ConsistencyResult | None = field(default=None, repr=False)
    score: float = field(default=float("inf"))
    rank: int = field(default=0)

    @staticmethod
    def _auto_label(params: dict) -> str:
        parts = [f"{k}={v}" for k, v in params.items()]
        return "{" + ", ".join(parts) + "}"


@dataclass
class SelectionResult:
    """Full output of :func:`select_model`.

    Attributes
    ----------
    best_params : dict
        Parameter dict of the winning candidate.
    best_label : str
        Label of the winning candidate.
    best_score : float
        JSD score (mean or max) of the winning candidate.
    criterion : str
        ``"mean"`` or ``"max"`` — the selection criterion used.
    candidates : list of ModelCandidate
        All candidates, sorted ascending by score (best first).
    input_samples : np.ndarray
        The actual input samples used (useful when drawn automatically).
    reference_input : any
        The reference input that was passed in.
    """

    best_params: dict
    best_label: str
    best_score: float
    criterion: str
    candidates: list[ModelCandidate]
    input_samples: np.ndarray
    reference_input: Any

    def summary(self) -> str:
        """Human-readable leaderboard."""
        width = max(len(c.label) for c in self.candidates) + 2
        header = (
            f"SelectionResult  (criterion: {self.criterion} JSD)\n"
            f"  Reference input : {self.reference_input}\n"
            f"  n_samples       : {len(self.input_samples)}\n"
            f"  n_candidates    : {len(self.candidates)}\n\n"
            f"  {'Rank':<6} {'Label':<{width}} "
            f"{'Score':>10}  {'Mean JSD':>10}  {'Max JSD':>10}  {'Std JSD':>10}\n"
            f"  {'-' * 6} {'-' * width} {'-' * 10}  {'-' * 10}  {'-' * 10}  {'-' * 10}"
        )
        rows = []
        for c in self.candidates:
            cr = c.consistency_result
            flag = " ◀ best" if c.rank == 1 else ""
            rows.append(
                f"  {c.rank:<6} {c.label:<{width}} "
                f"{c.score:>10.6f}  "
                f"{cr.mean:>10.6f}  "
                f"{cr.jsd_samples.max():>10.6f}  "
                f"{cr.std:>10.6f}"
                f"{flag}"
            )
        return header + "\n" + "\n".join(rows) + "\n"

    def get(self, label: str) -> ModelCandidate:
        """Retrieve a candidate by label."""
        for c in self.candidates:
            if c.label == label:
                return c
        raise KeyError(f"No candidate with label {label!r}")

    def scores(self) -> dict[str, float]:
        """Return ``{label: score}`` for all candidates."""
        return {c.label: c.score for c in self.candidates}


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------


def select_model(
    model_factory: Callable[..., Callable],
    param_list: list[dict],
    reference_input: Any,
    input_distribution: Any,
    *,
    criterion: Literal["mean", "max"] = "mean",
    n_samples: int = 300,
    random_state: int | None = None,
    labels: list[str] | None = None,
    n_grid: int = 1000,
    eps: float = 1e-300,
    divergence: Callable[[Any, Any], float] | None = None,
    bins: int = 100,
    verbose: bool = False,
) -> SelectionResult:
    """Rank models by ascending JSD. All candidates see the same inputs.

    Each entry of param_list is expanded as keyword arguments to model_factory.
    The resulting callable returns a predictive law or a vector of samples.
    Supply a pre-drawn input array or a distribution supporting rvs. For the
    latter n_samples and random_state control the common draw. n_grid and eps
    are passed through to consistency. To include held-out accuracy and model
    complexity use evaluate_models followed by rank_models.
    """
    if len(param_list) == 0:
        raise ValueError("param_list must contain at least one entry.")

    if criterion not in ("mean", "max"):
        raise ValueError(f"criterion must be 'mean' or 'max', got {criterion!r}.")

    if labels is not None and len(labels) != len(param_list):
        raise ValueError(
            f"labels length ({len(labels)}) must match param_list length ({len(param_list)})."
        )

    if labels is None:
        labels = [ModelCandidate._auto_label(params) for params in param_list]
    if len(set(labels)) != len(labels):
        raise ValueError(
            "labels must be unique. Supply explicit names for repeated parameters."
        )
    # Resolve input samples
    samples_arr = _resolve_samples(input_distribution, n_samples, random_state)

    # Evaluate each candidate
    candidates: list[ModelCandidate] = []

    for i, params in enumerate(param_list):
        label = labels[i]

        if verbose:
            print(f"[select_model] Evaluating {i + 1}/{len(param_list)}: {label} ...")

        model = model_factory(**params)
        cr = consistency(
            model,
            reference_input,
            samples_arr,
            n_grid=n_grid,
            eps=eps,
            divergence=divergence,
            bins=bins,
        )

        score = float(cr.mean) if criterion == "mean" else float(cr.jsd_samples.max())

        candidates.append(
            ModelCandidate(
                params=params,
                label=label,
                consistency_result=cr,
                score=score,
            )
        )

    # Rank ascending (lower score = more consistent = better)
    candidates.sort(key=lambda c: c.score)
    for rank, c in enumerate(candidates, start=1):
        c.rank = rank

    best = candidates[0]

    if verbose:
        print(f"[select_model] Done. Best: {best.label}  ({criterion} JSD = {best.score:.6f})")

    return SelectionResult(
        best_params=best.params,
        best_label=best.label,
        best_score=best.score,
        criterion=criterion,
        candidates=candidates,
        input_samples=samples_arr,
        reference_input=reference_input,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_samples(
    input_distribution: Any,
    n_samples: int,
    random_state: int | None,
) -> np.ndarray:
    """Return a numpy array of input samples.

    If *input_distribution* looks like a scipy frozen distribution
    (has ``.rvs``), draw ``n_samples`` from it.  Otherwise treat it
    as a pre-drawn sample array.
    """
    if hasattr(input_distribution, "rvs"):
        if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        raw = input_distribution.rvs(size=n_samples, random_state=random_state)
        return (
            np.asarray(raw, dtype=float).reshape(1, -1)
            if n_samples == 1 and np.ndim(raw) == 1 and np.size(raw) > 1
            else np.atleast_1d(raw)
        )

    # Pre-drawn samples
    if isinstance(input_distribution, np.ndarray):
        arr = input_distribution
    else:
        try:
            samples = list(input_distribution)
        except TypeError as err:
            raise ValueError(
                "expected a collection of inputs or a distribution with rvs"
            ) from err
        arr = np.empty(len(samples), dtype=object)
        arr[:] = samples
    if arr.ndim == 0:
        raise ValueError(
            "input_distribution must be a sample array "
            "or a scipy frozen distribution with .rvs()."
        )
    return arr
