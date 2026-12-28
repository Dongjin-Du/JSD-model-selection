"""PE pipe life models. Inputs [hoop stress in MPa, kelvin], output ln(hours)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from ...divergence import _vector

# Table 2. These priors describe Dataset I only, not a general recommendation.
PRIORS = {
    "RPM": ((-58, -30), (13567, 25039), (-2084, -402)),
    "NB1": ((-47, -26), (11018, 18285), (-13, -3)),
    "NB2": ((-48, -26), (12217, 21805), (-7, -1)),
    "BG": ((-51, -28), (12072, 20706), (-221, -64)),
    "ISO": ((-40, 30), (-5000, 20000), (-20, -3), (500, 5500)),
}
FAMILIES = tuple(PRIORS)


def design(family: str, inputs: ArrayLike) -> np.ndarray:
    """Linear design rows for Eqs. 1–5. ISO uses an independent fourth D."""
    x = np.asarray(inputs, dtype=float)
    if x.ndim not in (1, 2) or x.shape[-1] != 2 or not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("inputs must be positive finite [MPa, K] pairs")
    p, t = x[..., 0], x[..., 1]
    columns = [np.ones_like(p), 1 / t]
    if family == "RPM":
        columns.append(np.log(p) / t)
    elif family == "NB1":
        columns.append(p**2 / t)
    elif family == "NB2":
        columns.append(np.log(p))
    elif family == "BG":
        columns.append(p / t)
    elif family == "ISO":
        columns.extend([np.log(p), np.log(p) / t])
    else:
        raise ValueError(f"unknown family {family!r}, choose from {FAMILIES}")
    return np.stack(columns, axis=-1)


def operating_conditions(
    condition: str, n: int = 256, *, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """OC1/OC2 with arithmetic mean stress 10/0.1 MPa and COV 0.2."""
    if condition not in ("OC1", "OC2") or not isinstance(n, int) or n < 1:
        raise ValueError("provide OC1 or OC2 and a positive integer sample size")
    mean = 10.0 if condition == "OC1" else 0.1
    v = np.log1p(0.2**2)
    rng = np.random.default_rng(seed)
    stress = rng.lognormal(np.log(mean) - v / 2, np.sqrt(v), n)
    return np.array([mean, 293.0]), np.column_stack([stress, rng.uniform(291.0, 295.0, n)])


@dataclass(frozen=True)
class GaussianPipe:
    family: str
    coefficients: np.ndarray
    sigma: float

    def __post_init__(self):
        coef = _vector(self.coefficients, "coefficients")
        if self.family not in PRIORS or len(coef) != len(PRIORS[self.family]):
            raise ValueError("coefficient count must match a known family")
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be positive and finite")

    def __call__(self, x: ArrayLike):
        return norm(loc=design(self.family, x) @ self.coefficients, scale=self.sigma)


def fit_ls(
    family: str, inputs: ArrayLike, observations: ArrayLike, *, scale: str = "paper"
) -> GaussianPipe:
    """Calibrate by least squares. Use sqrt(SSE) or residual standard error."""
    matrix = design(family, inputs)
    y = _vector(observations, "observations")
    if matrix.ndim != 2 or len(matrix) != len(y) or len(y) <= matrix.shape[1]:
        raise ValueError("need n paired observations with n > number of parameters")
    beta, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
    if rank < matrix.shape[1]:
        raise ValueError("rank-deficient calibration design")
    if scale not in ("paper", "residual"):
        raise ValueError("scale must be paper or residual")
    sigma = float(np.linalg.norm(matrix @ beta - y))
    if scale == "residual":
        sigma /= np.sqrt(len(y) - rank)
    return GaussianPipe(family, beta, sigma)


@dataclass(frozen=True)
class PosteriorPipe:
    """Posterior parameter draws and post-burn-in move fraction."""

    family: str
    draws: np.ndarray
    acceptance_rate: float

    def __call__(self, x: ArrayLike) -> np.ndarray:
        """Propagate parameter uncertainty without adding observation noise."""
        return self.draws @ design(self.family, x).T


def fit_bayes(
    family: str,
    inputs: ArrayLike,
    observations: ArrayLike,
    *,
    steps: int = 200_000,
    burn_in: float = 0.7,
    cv: float = 0.2,
    seed: int = 42,
    bounds: ArrayLike | None = None,
) -> PosteriorPipe:
    """Independence Metropolis with a uniform box prior and matching proposal.

    Conditional SD is cv * abs(observed log life) as in the research notebook.
    Each rejection preserves the current state. Inspect mixing before inference.
    """
    matrix = design(family, inputs)
    y = _vector(observations, "observations")
    if matrix.ndim != 2 or len(y) != len(matrix) or np.any(y == 0):
        raise ValueError("need paired observations with nonzero log lifetimes")
    if (
        not isinstance(steps, int)
        or steps < 2
        or not 0 <= burn_in < 1
        or not np.isfinite(cv)
        or cv <= 0
    ):
        raise ValueError("invalid chain length, burn_in or cv")
    start = int(burn_in * steps)
    if steps - start < 2:
        raise ValueError("burn_in must leave at least two states")
    box = np.asarray(PRIORS[family] if bounds is None else bounds, dtype=float)
    if (
        box.shape != (matrix.shape[1], 2)
        or not np.isfinite(box).all()
        or np.any(box[:, 0] >= box[:, 1])
    ):
        raise ValueError("need one finite increasing pair of bounds per parameter")
    rng = np.random.default_rng(seed)
    proposals = rng.uniform(box[:, 0], box[:, 1], size=(steps, len(box)))
    # Gaussian normalizers are constant with respect to theta and cancel.
    log_likelihood = np.empty(steps)
    for i in range(0, steps, 4096):
        block = proposals[i : i + 4096]
        errors = (block @ matrix.T - y) / (cv * np.abs(y))
        log_likelihood[i : i + len(block)] = -0.5 * np.sum(errors**2, axis=1)
    if not np.isfinite(log_likelihood).all():
        raise ValueError("nonfinite log likelihood. Check scales and bounds")
    log_u = np.log1p(-rng.random(steps))
    states = np.zeros(steps, dtype=np.intp)
    current = 0
    for i in range(1, steps):
        if log_u[i] <= log_likelihood[i] - log_likelihood[current]:
            current = i
        states[i] = current
    retained = states[start:]
    rate = float(np.mean(np.diff(retained) != 0))
    if rate == 0:
        raise RuntimeError(
            "chain never moved after burn-in. Revisit prior bounds or run longer"
        )
    return PosteriorPipe(family, proposals[retained], rate)
