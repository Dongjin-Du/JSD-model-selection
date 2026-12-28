"""
jsd_consistency.plot
====================
Visualization utilities for JSD consistency results.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats

from .core import _UNSET, bind
from .decision import Ranking
from .divergence import _bounds

__all__ = [
    "plot_jsd",
    "plot_rul_families",
    "plot_predictive_families",
    "plot_selection",
    "plot_ranking",
    "plot_weights",
]


def plot_jsd(
    results: dict,
    *,
    title: str = "JSD Distribution",
    xlabel: str = "JS Divergence",
    highlight_best: bool = True,
    ax: plt.Axes | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the JSD distribution for one or more models.

    Parameters
    ----------
    results : dict
        Mapping of ``{label: ConsistencyResult}``.  Pass a single-key dict
        when comparing one model, or multiple keys to compare models.
    title : str
        Plot title.
    xlabel : str
        Label for the x-axis.
    highlight_best : bool
        If ``True`` and multiple models are supplied, draw the model with
        the lowest mean JSD with a thicker, solid line.
    ax : matplotlib Axes, optional
        Axes to draw into.  A new figure is created if ``None``.
    save_path : str, optional
        If given, the figure is saved to this path before being returned.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.get_figure()

    if not results:
        raise ValueError("results cannot be empty")
    colors = plt.cm.tab10(np.linspace(0, 0.85, len(results)))
    best_key = min(results, key=lambda k: results[k].mean) if highlight_best else None

    for (label, res), color in zip(results.items(), colors, strict=True):
        jsd_vals = res.jsd_samples
        if len(jsd_vals) < 3 or np.ptp(jsd_vals) == 0:
            ax.axvline(jsd_vals.mean(), color=color, label=label)
            continue

        kde = sp_stats.gaussian_kde(jsd_vals)
        x = np.linspace(max(0, jsd_vals.min() * 0.5), jsd_vals.max() * 1.3, 500)
        lw = 2.5 if label == best_key else 1.5
        ls = "-" if label == best_key else "--"
        ax.plot(
            x,
            kde(x),
            label=f"{label}  (μ={res.mean:.4f}, σ={res.std:.4f})",
            color=color,
            linewidth=lw,
            linestyle=ls,
        )
        ax.axvline(res.mean, color=color, linewidth=0.8, linestyle=":")

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_xlim(left=0)
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_predictive_families(
    model,
    reference_input,
    input_samples,
    *,
    theta=_UNSET,
    n_show: int = 40,
    x_label: str = "Model output",
    title: str = "Families of predicted distributions",
    ax: plt.Axes | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the family of predicted distributions over a set of input samples.

    For scalar PDF models, the dashed line marks the reference prediction.

    Parameters
    ----------
    model : callable
        Same signature as in :func:`~jsd_consistency.core.consistency`.
    reference_input : any
        The reference input.
    input_samples : sequence
        Input samples (same as passed to :func:`~jsd_consistency.core.consistency`).
    n_show : int
        Maximum number of sample distributions to draw (randomly subsampled).
    x_label : str
        Label for the horizontal axis.
    title : str
        Plot title.
    ax : matplotlib Axes, optional
    save_path : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.get_figure()

    model = bind(model, theta)
    samples = list(input_samples)
    rng = np.random.default_rng(0)
    idxs = rng.choice(len(samples), size=min(n_show, len(samples)), replace=False)

    ref_dist = model(reference_input)
    distributions = [model(samples[i]) for i in idxs]
    spans = [_bounds(d) for d in [ref_dist, *distributions]]
    grid = np.linspace(min(lo for lo, _ in spans), max(hi for _, hi in spans), 600)
    for i, dist in enumerate(distributions):
        ax.plot(
            grid,
            dist.pdf(grid),
            color="#4C72B0",
            alpha=0.25,
            linewidth=0.7,
            label="Samples" if i == 0 else "_nolegend_",
        )

    # Reference distribution
    ax.plot(
        grid,
        ref_dist.pdf(grid),
        color="#C44E52",
        linewidth=2.5,
        linestyle="--",
        label="Reference",
    )

    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel("PDF", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_selection(
    selection_result,
    *,
    title: str | None = None,
    max_candidates: int = 10,
    ax: plt.Axes | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Visualise a :class:`~jsd_consistency.selection.SelectionResult`.

    Draws two panels side by side:

    * **Left** — KDE of JSD distributions for each candidate (like
      :func:`plot_jsd` but built from a SelectionResult directly).
    * **Right** — bar chart of scores (mean or max JSD) so the ranking
      is immediately readable.

    Parameters
    ----------
    selection_result : SelectionResult
        Output of :func:`~jsd_consistency.selection.select_model`.
    title : str, optional
        Overall figure title.  Defaults to
        ``"Model Selection  (criterion: <criterion>)"``.
    max_candidates : int, default 10
        Cap on how many candidates to display (top-ranked first).
    ax : ignored
        Kept for API consistency; this function always creates its own figure.
    save_path : str, optional

    Returns
    -------
    matplotlib.figure.Figure
    """
    sr = selection_result
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    shown = sr.candidates[:max_candidates]
    n = len(shown)
    cmap = plt.cm.tab10(np.linspace(0, 0.85, max(n, 1)))

    fig, (ax_kde, ax_bar) = plt.subplots(1, 2, figsize=(13, 4))

    # ── Left: KDE of JSD distributions ──────────────────────────────
    for cand, color in zip(shown, cmap, strict=True):
        cr = cand.consistency_result
        jsd = cr.jsd_samples
        if len(jsd) < 3 or np.ptp(jsd) == 0:
            ax_kde.axvline(jsd.mean(), color=color, label=cand.label)
            continue
        kde = sp_stats.gaussian_kde(jsd)
        x = np.linspace(max(0, jsd.min() * 0.5), jsd.max() * 1.3, 500)
        lw = 2.5 if cand.rank == 1 else 1.2
        ls = "-" if cand.rank == 1 else "--"
        ax_kde.plot(
            x,
            kde(x),
            color=color,
            linewidth=lw,
            linestyle=ls,
            label=f"#{cand.rank} {cand.label}",
        )
        ax_kde.axvline(cr.mean, color=color, linewidth=0.7, linestyle=":")

    ax_kde.set_xlabel("JS Divergence", fontsize=11)
    ax_kde.set_ylabel("Density", fontsize=11)
    ax_kde.set_xlim(left=0)
    ax_kde.set_title("JSD Distributions", fontsize=12)
    ax_kde.legend(fontsize=8, loc="upper right")

    # ── Right: bar chart of scores ───────────────────────────────────
    labels = [f"#{c.rank} {c.label}" for c in shown]
    scores = [c.score for c in shown]
    colors_bar = [cmap[i] for i in range(n)]
    # highlight winner
    colors_bar[0] = "#C44E52"

    bars = ax_bar.barh(
        range(n)[::-1],
        scores,
        color=colors_bar,
        edgecolor="white",
        linewidth=0.5,
    )
    ax_bar.set_yticks(range(n)[::-1])
    ax_bar.set_yticklabels(labels, fontsize=8)
    ax_bar.set_xlabel(f"{sr.criterion.capitalize()} JSD", fontsize=11)
    ax_bar.set_title(f"Score Ranking  ({sr.criterion})", fontsize=12)
    ax_bar.axvline(shown[0].score, color="#C44E52", linewidth=1.0, linestyle="--", alpha=0.6)

    ax_bar.margins(x=0.2)
    for bar, score in zip(bars, scores, strict=True):
        ax_bar.text(
            score + ax_bar.get_xlim()[1] * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.4f}",
            va="center",
            fontsize=7,
        )

    fig.suptitle(
        title or f"Model Selection  (criterion: {sr.criterion} JSD)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
def plot_ranking(
    ranking: Ranking, *, ax: plt.Axes | None = None, title: str = "Weighted model score"
) -> plt.Figure:
    """Stack each model's three contributions. Their sum is the displayed score."""
    if ax is None:
        _, ax = plt.subplots(
            figsize=(8, 2.3 + 0.45 * len(ranking.models)), layout="constrained"
        )
    rows = ranking.models
    positions = np.arange(len(rows))
    left = np.zeros(len(rows))
    for data, label, color in zip(
        np.array([r.contributions for r in rows]).T,
        ("Accuracy", "Simplicity", "Robustness"),
        ("#176684", "#da8933", "#299882"),
        strict=True,
    ):
        ax.barh(positions, data, left=left, height=0.64, label=label, color=color)
        left += data
    ax.set_yticks(positions, labels=[r.label for r in rows])
    ax.invert_yaxis()
    for i, v in enumerate(left):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.14)
    ax.set_title(title, loc="left", weight="bold", pad=12)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12), frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    return ax.get_figure()


def plot_weights(
    sweep: list[Ranking],
    *,
    ax: plt.Axes | None = None,
    title: str = "Who wins as priorities change?",
) -> plt.Figure:
    """Each dot is a tested weight vector. Gray marks tied first places."""
    if not sweep:
        raise ValueError("sweep cannot be empty")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    h = np.sqrt(3) / 2
    groups = {}
    for result in sweep:
        a, _, r = result.weights
        key = result.winners[0] if len(result.winners) == 1 else None
        groups.setdefault(key, []).append((r + 0.5 * a, a * h))
    for i, (key, points) in enumerate(groups.items()):
        color = "#bbbfc3" if key is None else plt.cm.tab10(i % 10)
        ax.scatter(
            *np.array(points).T,
            s=min(48, 13000 / len(sweep)),
            color=color,
            linewidths=0,
            label=key or "Tie",
        )
    for x, y, label in (
        (0, -0.075, "Simplicity"),
        (0.5, h + 0.06, "Accuracy"),
        (1, -0.075, "Robustness"),
    ):
        ax.text(x, y, label, ha="center", va="center", fontsize=10)
    ax.set(xlim=(-0.16, 1.16), ylim=(-0.12, 1), aspect="equal")
    ax.axis("off")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.set_title(title, weight="bold")
    return ax.get_figure()


# v0.3 alias
plot_rul_families = plot_predictive_families
