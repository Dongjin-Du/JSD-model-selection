"""Compare predictive laws without sharing a model family. Run to render the README figure."""

import numpy as np
from scipy.stats import norm, t

from jsd_consistency import bind, evaluate_models, rank_models


def linear(x, theta):
    a, b, sigma = theta
    return norm(a + b * x, sigma)


def nonlinear(x, theta):
    a, b, c, scale, df = theta
    return t(df, loc=a + b * np.tanh(c * x), scale=scale)


def constant(x, theta):
    center, sigma = theta
    return norm(center, sigma)


candidates = {
    "Linear": (linear, [0.0, 0.8, 0.25]),
    "Saturating": (nonlinear, [0.0, 1.1, 1.3, 0.18, 5]),
    "Constant": (constant, [0.0, 0.45]),
}
models = {name: bind(f, theta) for name, (f, theta) in candidates.items()}
costs = {name: len(theta) for name, (_, theta) in candidates.items()}
validation_x = [-2.0, -1.0, -0.4, 0.0, 0.4, 1.0, 2.0]
validation_y = [-1.08, -0.9, -0.55, 0.08, 0.49, 0.93, 1.15]
evidence = evaluate_models(
    models,
    costs=costs,
    validation_inputs=validation_x,
    observations=validation_y,
    reference_input=0.0,
    input_samples=np.linspace(-0.5, 0.5, 51),
    rtol=0.0,
    atol=0.3,
)
ranking = rank_models(evidence, (6, 1, 3), complexity_scale=3)
print(ranking.summary())


def figure(models, ranking, x, y):
    """Draw predictive means and score contributions for this worked example."""
    import matplotlib.pyplot as plt

    from jsd_consistency import plot_ranking

    fig, (ax, bar) = plt.subplots(1, 2, figsize=(12, 4), width_ratios=(0.98, 1.22))
    fig.subplots_adjust(left=0.07, right=0.975, wspace=0.36, bottom=0.27, top=0.79)
    ax.set_title("Predictive means", loc="left", weight="bold", pad=12)
    grid = np.linspace(-2.2, 2.2, 61)
    for (label, model), color in zip(
        models.items(), ["#3556ac", "#007365", "#ac5835"], strict=True
    ):
        ax.plot(grid, [model(point).mean() for point in grid], color=color, label=label, lw=2.6)
    ax.scatter(x, y, c="#15273c", s=44, zorder=3, edgecolor="white", linewidth=1.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set(
        xlabel="Input",
        ylabel="Output",
        xticks=[-2, -1, 0, 1, 2],
        yticks=[-1.5, -0.75, 0, 0.75, 1.5],
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.26),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
        fontsize=9,
    )
    plot_ranking(ranking, ax=bar, title="Weighted score")
    bar.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    bar.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.26),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
        fontsize=9,
    )
    fig.text(
        0.07,
        0.937,
        "SYNTHETIC EXAMPLE    /    Seven held-out observations in black",
        color="#476678",
        fontsize=11,
    )
    fig.text(
        0.57,
        0.937,
        "WEIGHTS    /    60% accuracy    10% complexity    30% robustness",
        color="#476678",
        fontsize=11,
    )
    return fig


if __name__ == "__main__":
    import matplotlib as mpl

    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "jsd-v4"}):
        figure(models, ranking, validation_x, validation_y).savefig(
            "example5.svg", metadata={"Date": None}
        )
