"""Compare pure consistency with validation-aware selection."""

import numpy as np
from scipy.stats import norm

from jsd_consistency import (
    Evidence,
    plot_selection,
    plot_weights,
    rank_models,
    select_model,
    validate,
    weight_sweep,
)


def factory(gain, scale):
    def model(x):
        return norm(2 + gain * x, scale)

    return model


def main():
    configs = [dict(gain=1, scale=0.2), dict(gain=0.5, scale=0.3), dict(gain=0, scale=0.25)]
    result = select_model(
        factory,
        configs,
        0,
        norm(0, 0.3),
        n_samples=128,
        random_state=12,
        labels=["Linear", "Damped", "Constant"],
    )
    print(result.summary())
    plot_selection(result, save_path="example4_consistency.png")
    x = np.array([-0.8, -0.3, 0.1, 0.5, 0.9])
    y = np.array([1.24, 1.61, 2.12, 2.43, 2.95])
    costs = {"Linear": 3, "Damped": 2, "Constant": 1}
    evidence = {}
    for c in result.candidates:
        validation = validate(factory(**c.params), x, y)
        evidence[c.label] = Evidence.from_result(
            validation.reliability, costs[c.label], c.consistency_result
        )
    print(rank_models(evidence, weights=(5, 2, 3), complexity_scale=2).summary())
    plot_weights(weight_sweep(evidence, steps=32, complexity_scale=2)).savefig(
        "example4_weights.png"
    )


if __name__ == "__main__":
    main()
