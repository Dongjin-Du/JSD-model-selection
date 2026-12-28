"""Jensen–Shannon divergence in nats, including empirical predictions."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, rel_entr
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
    """Equal-width shared bins for draws of shape (n,) or (n, d).

    For joint draws, count only occupied cells. Sparse overlap can still
    strongly bias JSD upward. Check bin resolution and sample size.
    """
    _check_grid(bins, 0)
    a, b = np.asarray(p_samples, dtype=float), np.asarray(q_samples, dtype=float)
    if a.ndim == 2 or b.ndim == 2:
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.shape[1] != b.shape[1]
            or not a.size
            or not b.size
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("expected finite draw matrices with the same event dimension")
        pooled = np.vstack((a, b))
        cells = np.empty(pooled.shape, dtype=np.int64)
        for j, col in enumerate(pooled.T):
            cuts = np.linspace(col.min(), col.max(), bins + 1)[1:-1]
            cells[:, j] = np.searchsorted(cuts, col, side="right")
        _, ids = np.unique(cells, axis=0, return_inverse=True)
        ids = ids.reshape(-1)
        size = int(ids.max()) + 1
        return jsd_masses(
            np.bincount(ids[: len(a)], minlength=size),
            np.bincount(ids[len(a) :], minlength=size),
        )
    a, b = _vector(a, "p_samples"), _vector(b, "q_samples")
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


def categorical(probabilities: ArrayLike, labels: Iterable | None = None) -> dict:
    """Attach class labels to a vector of masses, using indices if labels are omitted."""
    probs = _mass(probabilities)
    keys = list(range(len(probs)) if labels is None else labels)
    if len(keys) != len(probs) or len(set(keys)) != len(keys):
        raise ValueError("provide one unique label per class")
    return dict(zip(keys, probs.tolist(), strict=True))


def jsd_categorical(p: Mapping, q: Mapping) -> float:
    """Exact JSD of finite laws, keyed by outcome. Missing keys have zero mass."""
    keys = tuple(dict.fromkeys((*p, *q)))
    return jsd_masses([p.get(k, 0.0) for k in keys], [q.get(k, 0.0) for k in keys])


def jsd_monte_carlo(
    p: Any,
    q: Any,
    *,
    n_samples: int = 4096,
    seed: int = 0,
    sample: Callable | None = None,
    log_prob: Callable | None = None,
) -> float:
    """Estimate joint JSD on a common measure with equally many draws from each law.

    sample(law, n, rng) draws n events. log_prob(law, events) must return one
    normalized log density per event, summing over event dimensions. Defaults
    use the SciPy rvs/logpdf interface. A fixed seed reuses random numbers.
    """
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")

    def contribution(law):
        rng = np.random.default_rng(seed)
        events = (
            law.rvs(size=n_samples, random_state=rng)
            if sample is None
            else sample(law, n_samples, rng)
        )

        def logs(d):
            values = np.asarray(
                d.logpdf(events) if log_prob is None else log_prob(d, events), dtype=float
            )
            if values.shape == () and n_samples == 1:
                values = values.reshape(1)
            if values.shape != (n_samples,):
                raise ValueError("log_prob must give one joint log density per draw")
            return values

        a, b = logs(p), logs(q)
        own = a if law is p else b
        if (
            not np.isfinite(own).all()
            or np.isnan(a).any()
            or np.isnan(b).any()
            or np.isposinf(a).any()
            or np.isposinf(b).any()
        ):
            raise ValueError("invalid log densities on sampled events")
        # Under M=(P+Q)/2 the integrand is the KL of label posterior vs fair coin.
        # This is bounded even for disjoint supports, unlike naive log ratios.
        u = expit(a - b)
        return np.mean(rel_entr(u, 0.5) + rel_entr(1 - u, 0.5))

    return float(np.clip((contribution(p) + contribution(q)) / 2, 0, LOG2))


def predictive_jsd(
    p: Any, q: Any, *, n_grid: int = 1000, eps: float = 1e-300, bins: int = 100
) -> float:
    """Choose a JSD estimator from the representation of a predictive law."""
    if isinstance(p, Mapping) or isinstance(q, Mapping):
        if not isinstance(p, Mapping) or not isinstance(q, Mapping):
            raise TypeError("use a label-to-mass mapping at every input")
        return jsd_categorical(p, q)
    if all(hasattr(d, "ppf") and hasattr(d, "cdf") for d in (p, q)):
        return jsd_distributions(p, q, n_grid=n_grid, eps=eps)
    if all(hasattr(d, "rvs") and hasattr(d, "logpdf") for d in (p, q)):
        return jsd_monte_carlo(p, q)
    if all(hasattr(d, "pdf") for d in (p, q)):
        return jsd_distributions(p, q, n_grid=n_grid, eps=eps)
    try:
        return jsd_samples(p, q, bins=bins)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"Expected predictive draws or a supported law. For a custom law "
            f"pass divergence=your_jsd. {err}"
        ) from err
