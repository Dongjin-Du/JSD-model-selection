# Model-independent predictive consistency

[Notebook](../Model_selection.ipynb) · [Authors’ case study](pe-pipe.md) · [API examples](../examples)

## What the model must expose

Let $f_i(x,\theta_i)$ be the predictive law of the outcome $Y$ under candidate $i$. A parameter can be a vector, a dictionary, a trained model or an entire posterior sample. This library treats it as an opaque object. Supply fitted parameters or a fitted predictor. The library does no training and never inspects the model's coefficients.

The reference input and test inputs need only have the structure expected by your function. If the candidates require different representations, adapt the same input inside each predictor. The outcome space, units and validation target should remain consistent across candidates.

- `consistency(f, ref, xs, theta=theta)` calls `f(ref, theta)` once and `f(x, theta)` for each element of `xs`. Without `theta` it calls a one-argument model.
- `bind(f, theta)` fixes a parameter object by reference. An explicit `theta=None` is passed through. Keep the bound state fixed during comparison.
- `bind(f, theta, transform=adapter)` converts the returned law after prediction. The adapter can detach an external tensor, convert units, take draws or attach class labels.
- `evaluate_models` reuses the same validation cases and operating inputs for all named predictors. It returns per-model evidence. `rank_models` combines those values under the selected priorities.
- `select_model` keeps the older parameter-factory interface for ranking by mean or maximum JSD alone. `consistency_front` retains the nondominated set of mean and standard deviation after any application-specific screening.

## Measuring change without validation data

For each input $x_j$ and reference $x_r$, compute $P=f(x_r,\theta)$, $Q_j=f(x_j,\theta)$ and $M_j=(P+Q_j)/2$. The Jensen–Shannon divergence in nats is

$$
J_j=\tfrac12 D_{\mathrm{KL}}(P\parallel M_j)+\tfrac12 D_{\mathrm{KL}}(Q_j\parallel M_j).
$$

Each $J_j$ lies in $[0,\ln 2]$. The implementation returns individual divergences, their mean, population variance and standard deviation. SciPy's `jensenshannon` returns the **distance**, $\sqrt{J_j}$. Use `result.js_distances` for that convention. If you supply your own divergence callback, square the SciPy distance and use natural logs.

The chosen inputs define what consistency means. A broad predictive distribution or a model insensitive to all inputs can earn a high robustness score. Strong response to an important input may be physically correct. Check the relevance of the perturbations and assess held-out accuracy separately.

## Predictive representations

### Class probabilities

```python
from jsd_consistency import bind, categorical, consistency

def predict_proba(x, table):
    return table[x]

table = {"quiet": [0.9, 0.1], "busy": [0.3, 0.7]}
model = bind(predict_proba, table,
             transform=lambda p: categorical(p, ["short", "long"]))
print(consistency(model, "quiet", ["quiet", "busy"]).summary())
```

Label-to-mass mappings are normalized and aligned by key. A missing class receives probability zero. Bare arrays always mean empirical draws. For a fitted classifier, a typical wrapper returns `categorical(estimator.predict_proba([x])[0], estimator.classes_)`.

### Univariate distributions and simulators

For scalar laws, `jsd_distributions` pools CDF bin boundaries from quantiles of both distributions and includes the tails. A midpoint integration fallback handles PDF objects with known bounds. Refine `n_grid` to check discretization error.

For an implicit law, return reproducible predictive draws. Each row represents one event, including all its components. `jsd_samples` compares joint histograms with shared edges and counts only occupied cells. Histogram bias can be severe when overlap is sparse, particularly as dimension grows. Check several resolutions and sample sizes. `jsd_samples_kde` provides a univariate alternative for nonconstant draws. If the simulator permits, use common random numbers to separate Monte Carlo fluctuations from model response.

### Joint laws with a sampler and density

Given normalized densities with respect to the same measure, let $u(y)=p(y)/(p(y)+q(y))$. JSD is the expectation under the equal mixture of

$$
u\ln(2u)+(1-u)\ln(2(1-u)).
$$

`jsd_monte_carlo` estimates this expectation with equal sample counts from the two laws. It computes the posterior mixture weight from the log-density difference. Estimation uses joint log densities so that a change in dependence between outputs remains visible even if all univariate marginals agree. The default is 4,096 events per law with a shared seed. Vary the seed and sample count for close calls.

```python
from functools import partial
import numpy as np
from scipy.stats import multivariate_normal
from jsd_consistency import consistency, jsd_monte_carlo

def f(x, theta):
    return multivariate_normal(mean=theta @ x, cov=np.eye(2))

estimate = partial(jsd_monte_carlo, n_samples=8192, seed=7)
result = consistency(f, [0, 0], [[0, 0], [1, 0]],
                     theta=np.eye(2), divergence=estimate)
print(result.summary())
```

For other libraries supply `sample(law, n, rng)` and `log_prob(law, events)` to `jsd_monte_carlo`. The second function must return one normalized joint log density per event. Do not combine log densities defined on different base measures. For discrete, singular or mixed laws, use a common explicit measure or a suitable custom JSD.

### Custom distribution objects

```python
from dataclasses import dataclass
from jsd_consistency import bind, evaluate_models, jsd_masses, rank_models

@dataclass
class Forecast:
    probability: float

def f(x, theta):
    return Forecast(theta[x])

def divergence(p, q):
    return jsd_masses([p.probability, 1-p.probability],
                      [q.probability, 1-q.probability])

def score(p, y):
    return 1 - (p.probability - y)**2

rows = evaluate_models(
    {"A": bind(f, [0.1, 0.9]), "B": bind(f, [0.3, 0.7])},
    costs={"A": 2, "B": 2},
    validation_inputs=[0, 1], observations=[0, 1],
    reference_input=0, input_samples=[0, 1],
    divergence=divergence, score=score,
)
print(rank_models(rows).summary())
```

The callbacks receive model outputs directly. A divergence callback needs to implement JSD in nats. Scalar range checks cannot verify that a user-defined estimator computes the intended quantity. If a model only exposes point predictions, it needs an explicit observation or uncertainty model before applying this method.

## Validation and decision weights

When observations are available, `predictive_accuracy` averages a bounded utility for each held-out case. Scalar CDFs and predictive draws use the probability in an open band of radius `atol + rtol * abs(y)`. Vector draws must fall inside every component's band. Select a positive absolute tolerance near zero. Class mappings use $1-\tfrac12\sum_k(p_k-\mathbf{1}_{k=y})^2$, a rescaled Brier score. For general joint laws supply an application-appropriate `score(law, y)` in $[0,1]$. Use the same utility for all competing models. `validate` additionally provides scalar regression diagnostics for users who need them.

The weighted extension averages three utilities using nonnegative weights with positive sum.

$$
S = \frac{w_A A + w_C/(1+c/c_0) + w_R\left(1-\sqrt{\mu_J^2+\sigma_J^2}/\ln 2\right)}{w_A+w_C+w_R}.
$$

- $A$ is the validation utility.
- $c$ is a nonnegative complexity cost. Choose a common scale $c_0>0$ before comparison. A model costing $c_0$ receives half credit for simplicity. The default scale is one cost unit.
- $\sqrt{\mu_J^2+\sigma_J^2}$ equals the root mean square JSD. This uses both the level and spread of the predictive response.

The score defaults to equal weights. An optional `min_accuracy` excludes low-accuracy models before scoring. Costs and scores are independent of the other models in the pool. `ranking.winners` reports ties within $10^{-12}$ of the maximum. `weight_sweep` evaluates a grid of preferences without repeating inference. Its frequencies describe sensitivity to decision preferences, without providing statistical confidence.

The weighted score and adapters are software extensions. The [original research example](pe-pipe.md) describes the published two-step comparison.
