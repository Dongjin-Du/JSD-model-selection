"""Univariate Jensen–Shannon divergence in nats, including empirical predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import rel_entr
from scipy.stats import gaussian_kde

LOG2 = float(np.log(2.0))


def _vector(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not arr.size or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return arr


def _mass(values: ArrayLike) -> np.ndarray:
    m = _vector(values, "mass")
    if m.min() < 0 or m.max() == 0:
        raise ValueError("masses must be nonnegative with positive total")
    m = m / m.max()
    return m / m.sum()


def jsd_masses(p: ArrayLike, q: ArrayLike) -> float:
    """Compare counts or probabilities on the same ordered support (Eq. 20)."""
    a, b = _mass(p), _mass(q)
    if a.shape != b.shape:
        raise ValueError("mass vectors must have the same length")
    mix = (a + b) / 2
    # rel_entr handles a zero numerator, including an empty bin in both samples.
    value = (rel_entr(a, mix).sum() + rel_entr(b, mix).sum()) / 2
    return float(np.clip(value, 0, LOG2))


def _check_grid(n_grid: int, eps: float) -> None:
    if not isinstance(n_grid, (int, np.integer)) or n_grid < 2:
        raise ValueError("n_grid must be an integer >= 2")
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")


def _bounds(dist: Any) -> tuple[float, float]:
    for method in ("ppf", "support", "mean"):
        if not hasattr(dist, method):
            continue
        if method == "ppf":
            lo, hi = dist.ppf(1e-8), dist.ppf(1 - 1e-8)
        elif method == "support":
            lo, hi = dist.support()
        elif hasattr(dist, "std"):
            mu, radius = dist.mean(), 8 * dist.std()
            lo, hi = mu - radius, mu + radius
        else:
            continue
        if np.isfinite([lo, hi]).all() and lo < hi:
            return float(lo), float(hi)
    raise ValueError("Cannot infer finite PDF bounds from ppf, support or mean/std")


def _cdf_masses(dist: Any, edges: np.ndarray) -> np.ndarray:
    values = np.asarray(dist.cdf(edges), dtype=float)
    if values.shape != edges.shape or not np.isfinite(values).all():
        raise ValueError("CDF must return finite probabilities for each edge")
    differences = np.diff(values, prepend=0.0, append=1.0)
    if differences.min() < -1e-12:
        raise ValueError("CDF must be nondecreasing and in [0, 1]")
    return differences.clip(min=0)


def _integrate(p, q, edges: np.ndarray, eps: float) -> float:
    widths = np.diff(edges)
    mid = edges[:-1] + widths / 2

    def masses(pdf):
        density = np.asarray(pdf(mid), dtype=float)
        if density.shape != widths.shape or np.any(density < 0) or not np.any(density > 0):
            raise ValueError("PDF must return nonnegative densities with positive integral")
        return (density + eps) * widths

    return jsd_masses(masses(p), masses(q))


def jsd_distributions(
    p_dist: Any, q_dist: Any, *, n_grid: int = 1000, eps: float = 1e-300
) -> float:
    """Estimate JSD from pooled quantile bins, including both tails.

    Both distributions contribute n_grid - 1 interior quantiles to the grid.
    For objects without a vector CDF/PPF pair, use midpoint PDF integration
    on the union of two linear grids. Only the PDF fallback uses eps.
    For finite categorical laws prefer jsd_masses on aligned categories.
    """
    _check_grid(n_grid, eps)
    pair = (p_dist, q_dist)
    if all(hasattr(d, "cdf") and hasattr(d, "ppf") for d in pair):
        # Concentrate edges at both tails. Pooling preserves narrow modes even
        # when the two scales differ by many orders of magnitude.
        probs = np.sin(np.arange(1, n_grid) * (np.pi / (2 * n_grid))) ** 2
        cuts = [np.asarray(d.ppf(probs), dtype=float) for d in pair]
        if any(c.shape != probs.shape or not np.isfinite(c).all() for c in cuts):
            raise ValueError("PPF must return finite quantiles for probabilities in (0, 1)")
        edges = np.unique(np.concatenate(cuts))
        if any(hasattr(d, "pmf") for d in pair):
            edges = np.unique(np.concatenate([edges, np.nextafter(edges, -np.inf)]))
        return jsd_masses(*(_cdf_masses(d, edges) for d in pair))

    if not all(hasattr(d, "pdf") for d in pair):
        raise TypeError("Expected distributions with cdf/ppf or pdf and finite bounds")
    edges = np.unique(np.concatenate([np.linspace(*_bounds(d), n_grid + 1) for d in pair]))
    return _integrate(p_dist.pdf, q_dist.pdf, edges, eps)


def jsd_samples(p_samples: ArrayLike, q_samples: ArrayLike, *, bins: int = 100) -> float:
    """JSD from shared equal-width histogram bins, including the largest draw."""
    _check_grid(bins, 0)
    a, b = _vector(p_samples, "p_samples"), _vector(q_samples, "q_samples")
    low, high = min(a.min(), b.min()), max(a.max(), b.max())
    if low == high:
        return 0.0
    edges = np.linspace(low, high, bins + 1)
    return jsd_masses(np.histogram(a, edges)[0], np.histogram(b, edges)[0])


def jsd_samples_kde(
    p_samples: ArrayLike,
    q_samples: ArrayLike,
    *,
    n_grid: int = 1000,
    eps: float = 1e-300,
    bw_method: str | float | None = None,
) -> float:
    """Gaussian KDE estimate on a pooled grid. For point masses use jsd_samples."""
    _check_grid(n_grid, eps)
    estimators, grids = [], []
    for draws in (p_samples, q_samples):
        x = _vector(draws, "samples")
        if np.ptp(x) == 0:
            raise ValueError(
                "KDE requires nonconstant draws. Use jsd_samples for point masses."
            )
        kde = gaussian_kde(x, bw_method=bw_method)
        pad = 7 * np.sqrt(kde.covariance[0, 0])
        estimators.append(kde)
        grids.append(np.linspace(x.min() - pad, x.max() + pad, n_grid + 1))
    return _integrate(*estimators, np.unique(np.concatenate(grids)), eps)
