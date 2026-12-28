# JSD consistency

[![Tests](https://github.com/Dongjin-Du/JSD-model-selection/actions/workflows/ci.yml/badge.svg)](https://github.com/Dongjin-Du/JSD-model-selection/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/IJPVP-105108-176684)](https://doi.org/10.1016/j.ijpvp.2023.105108)
[![Python](https://img.shields.io/badge/Python-3.10%2B-276c60)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-546579)](LICENSE)

**Which life model should you trust when accelerated tests are available but field failures are rare?** Validate probabilistic predictions on held-out tests, then measure how much the predictive distribution shifts across likely operating conditions.

[Interactive notebook](Model_selection.ipynb) · [Methods and assumptions](docs/methods.md) · [Published summary data](jsd_consistency/data/published.csv) · [Examples](examples)

![Rank changes under the weighted extension for Dataset I at 10 MPa. NB1, NB2 and RPM lead under different priorities.](docs/priorities.svg)

The figure applies a **post-publication weighted score** to the six models shortlisted in Tables 3–4 of [Du, Karve & Mahadevan (2024)](https://doi.org/10.1016/j.ijpvp.2023.105108). The published two-step comparison selects RPM (BI) in this scenario. Equal weights select NB2 (BI) by a small margin. These scores illustrate a choice of priorities. They do not measure field accuracy.

## Start in a notebook

Download the repository and open [Model_selection.ipynb](Model_selection.ipynb) in Jupyter. Run the installation cell once if needed. The notebook checks four published comparisons, fits ten candidates on **simulated** measurements, and includes sliders for the three weights and a minimum accuracy requirement.

For a local Python installation, run `python -m pip install -e ".[notebook]"` from the repository root. The package also works with `python -m pip install .` for scripts.

## Compare the two rules

```python
from jsd_consistency import consistency_front, rank_models, Weights
from jsd_consistency.study import published_evidence

rows = published_evidence(dataset=1, condition="OC1")
print(consistency_front(rows))  # ('RPM (BI)',)

priorities = Weights(accuracy=1, complexity=1, robustness=1)
ranking = rank_models(rows, priorities, complexity_scale=3)
print(ranking.winners)  # ('NB2 (BI)',)
print(ranking.summary())  # Each row shows contributions and their sum
```

| Question | Function | Interpretation |
| --- | --- | --- |
| Does a model fit held-out observations? | `validate` | Higher probability inside the tolerance band is better |
| How much do predictions move? | `consistency` | Lower Jensen–Shannon divergence (JSD) is better |
| Which shortlisted models minimize both mean and spread? | `consistency_front` | Returns all nondominated models |
| Which parameter setting has the smallest mean or maximum JSD? | `select_model` | Original factory interface, ascending score |
| How should three priorities trade off? | `rank_models` | Weighted utilities, descending score |
| Does the decision depend on the weights? | `weight_sweep` and `plot_weights` | Evaluate a triangular grid without refitting |

### How the new score works

$$
S = \frac{w_A A + w_C\, (1+c/c_0)^{-1} + w_R \left(1-\frac{\sqrt{\mu_J^2+\sigma_J^2}}{\ln 2}\right)}
{w_A+w_C+w_R}.
$$

- **Accuracy** $A$ is mean predictive probability within a tolerance of each held-out observation.
- **Complexity** $c$ is a nonnegative cost. The pipe examples count parameters. A model costing $c_0$ gets half credit for simplicity.
- **Robustness** rewards small changes in the predictive distribution. $\mu_J$ and $\sigma_J$ are the mean and population standard deviation of JSD in nats.

All three utilities lie in $[0,1]$. Equal weights are the starting point. Use nonnegative priorities with at least one positive weight. Fix the cost scale and weights before a decision. A model that always predicts the same distribution can be perfectly consistent and inaccurate. Use `min_accuracy` to guard against that failure.

## Bring your own models

Each callable returns a scalar SciPy distribution or a one-dimensional array of predictive draws. The same validation and operating inputs are used for every model.

```python
from scipy.stats import norm
from jsd_consistency import evaluate_models, rank_models

models = {
    "linear": lambda x: norm(2 + x, 0.2),
    "constant": lambda x: norm(2, 0.2),
}
evidence = evaluate_models(
    models,
    costs={"linear": 2, "constant": 1},
    validation_inputs=[-0.8, -0.3, 0.1, 0.5, 0.9],
    observations=[1.24, 1.61, 2.12, 2.43, 2.95],
    reference_input=0.0,
    input_samples=[-0.4, -0.2, 0.0, 0.2, 0.4],
)
print(rank_models(evidence, (5, 2, 3), complexity_scale=2, min_accuracy=0.3).summary())
```

If no validation observations exist, use `consistency` or `select_model` alone. Report the resulting sensitivity to operating inputs separately from predictive accuracy.

## Research example

The five polyethylene pipe families are RPM, NB1, NB2, BG and ISO. Each can be calibrated by least squares (LS) or Bayesian inference (BI). The [pipe example](examples/example2_pe_pipe_rul.py) includes log-life prediction, independent validation, complexity diagnostics and two intended-use scenarios.

| Reported shortlist | OC1 · 10 MPa | OC2 · 0.1 MPa |
| --- | --- | --- |
| Dataset I · Tables 3–4 | RPM (BI) | BG (BI) |
| Dataset II · Tables 6–7 | RPM (BI) | NB2 (BI) |

These four checks use the published rounded summaries. They do not repeat the original calibrations. The original experimental files are excluded. The [methods guide](docs/methods.md) explains numerical differences between divergence and distance, calibration choices, and limits on interpreting the results.

## Development

Install `python -m pip install -e ".[dev,notebook]"`. Run `python -m pytest -q`, `ruff check jsd_consistency tests examples/*.py` and `python -m build`. CI exercises Python 3.10–3.13, checks installed package data, and executes the notebook on Python 3.12.

## Reference

Dongjin Du, Pranav Karve and Sankaran Mahadevan (2024). [Calibration, validation, and selection of hydrostatic testing-based remaining useful life prediction models for polyethylene pipes](https://doi.org/10.1016/j.ijpvp.2023.105108). *International Journal of Pressure Vessels and Piping*, 207, 105108.

The MIT license covers the software. Please cite the paper when using its method or reported statistics.
