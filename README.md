# JSD consistency

[![Tests](https://github.com/Dongjin-Du/JSD-model-selection/actions/workflows/ci.yml/badge.svg)](https://github.com/Dongjin-Du/JSD-model-selection/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-276c60)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-546579)](LICENSE)

**Compare probabilistic models through their predictions.** Supply a function $f(x,\theta)$ that returns a distribution over outcomes. The function can wrap a fitted estimator, a physical simulator, a Bayesian model or a neural network. Each candidate can have its own architecture, parameters and training procedure.

[Interactive notebook](Model_selection.ipynb) · [Methods and adapters](docs/methods.md) · [Examples](examples) · [Authors’ case study](docs/pe-pipe.md)

![Three predictors on synthetic data. A constant forecast earns full robustness credit but ranks last after validation.](docs/comparison.svg)

In this [worked example](examples/example5_predictors.py), the constant predictor barely explains the observations. It still gets perfect consistency because its output never changes. Combining held-out accuracy, model complexity and robustness favors the saturating predictor under the illustrated weights.

## Start with your own function

Download the repository and open [Model_selection.ipynb](Model_selection.ipynb) in Jupyter. The first code cell includes an optional installation command. For scripts, install with `python -m pip install .` from the project root.

```python
import numpy as np
from scipy.stats import norm
from jsd_consistency import consistency

def f(x, theta):
    offset, gain, scale = theta
    return norm(offset + gain * x, scale)

result = consistency(
    f, theta=[0., 0.8, 0.25],
    reference_input=0.,
    input_samples=np.linspace(-0.5, 0.5, 51),
)
print(result.summary())
```

The library holds $\theta$ fixed and compares the full predictive distribution at each input with the one at the reference. A smaller Jensen–Shannon divergence (JSD) means less change over the chosen inputs. This calculation needs no observations. It cannot establish accuracy on its own.

## Compare different model families

Use `bind(f, theta)` to fix each parameter object. A fitted callable `model(x)` works directly. Candidates need a common outcome and comparable validation scores. They can use different parameter spaces.

```python
from scipy.stats import norm, t
from jsd_consistency import bind, evaluate_models, rank_models

def linear(x, theta):
    a, b, scale = theta
    return norm(a + b * x, scale)

def heavy_tailed(x, theta):
    return t(df=theta["df"], loc=x, scale=theta["scale"])

models = {
    "linear": bind(linear, [0., 0.8, 0.25]),
    "heavy tailed": bind(heavy_tailed, {"df": 5, "scale": 0.3}),
}
rows = evaluate_models(
    models, costs={"linear": 3, "heavy tailed": 2},
    validation_inputs=[-1., 0., 1.], observations=[-0.9, 0.08, 0.93],
    reference_input=0., input_samples=[-0.5, -0.25, 0.25, 0.5],
    rtol=0., atol=0.3,
)
ranking = rank_models(rows, weights=(6, 1, 3), complexity_scale=3)
print(ranking.summary())
```

Weights refer to **accuracy, complexity and robustness**, in that order. Costs can represent parameter count, latency or another nonnegative measure shared by the candidates. [Explore weight sensitivity](Model_selection.ipynb) without refitting.

## What can a predictor return?

| Output of $f(x,\theta)$ | How to supply it |
| --- | --- |
| Univariate probability law | Return a SciPy-style distribution with CDF and quantiles, or a density with finite integration bounds |
| Class probabilities | Return a label-to-mass mapping or `categorical(probabilities, labels)` |
| Predictive draws | Return an array shaped `(draws,)` or `(draws, event_dimension)` |
| Joint distribution | Use `rvs` and `logpdf`, or provide sampling and joint log-density functions to `jsd_monte_carlo` |
| Native distribution object | Adapt with `bind(..., transform=...)` or supply `divergence(p, q)` and, for validation, `score(p, y)` |

Plain arrays mean draws. Label a vector of class probabilities explicitly. For a custom law, the comparison function must return JSD in nats. A validation callback returns a utility from zero to one. See [examples of custom distributions and estimators](docs/methods.md).

## Authors’ application

The method originated in [Du, Karve & Mahadevan (2024)](https://doi.org/10.1016/j.ijpvp.2023.105108). The [polyethylene pipe case study](docs/pe-pipe.md) applies the same interface to five remaining-life models. Its [separate notebook](PE_pipe.ipynb) checks the reported shortlists and fits models on simulated observations. The three-criterion weighted decision rule is a later extension.

## Development

Use `python -m pip install -e ".[dev,notebook]"`, then `python -m pytest -q` and `python -m build`. CI checks Python 3.10–3.13, installed package data and both notebooks. Versions 0.3 and 0.4 share the original `select_model` factory API. Older imports from `jsd_consistency.pipe` and `jsd_consistency.study` still work.

See [CITATION.cff](CITATION.cff) for the software and paper references. The MIT license covers the software.
