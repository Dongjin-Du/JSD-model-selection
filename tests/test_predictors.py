"""Contract tests for f(x, theta), independent of any application domain."""

from dataclasses import dataclass

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from jsd_consistency import (
    bind,
    brier_utility,
    categorical,
    consistency,
    evaluate_models,
    jsd_categorical,
    jsd_distributions,
    jsd_masses,
    jsd_monte_carlo,
    jsd_samples,
    predictive_accuracy,
    predictive_jsd,
    rank_models,
    select_model,
    validate,
)


def test_theta_identity_input_shapes_and_one_reference_call():
    seen = []
    theta = {"offset": np.ones((2, 2))}

    def f(x, params):
        seen.append(params)
        return norm(np.sum(x + params["offset"]), 1)

    xs = np.arange(12.0).reshape(3, 2, 2)
    result = consistency(f, xs[0], xs, theta=theta)
    assert len(seen) == 4
    assert all(arg is theta for arg in seen)
    assert result.jsd_samples[0] == 0
    assert result.jsd_samples[1] > 0.69
    np.testing.assert_allclose(
        result.jsd_samples, consistency(bind(f, theta), xs[0], xs).jsd_samples
    )
    assert validate(f, xs, [10, 26, 42], theta=theta).sse == 0


def test_explicit_none_and_bound_predictor():
    def f(x, theta):
        assert theta is None
        return {x: 1}

    out = consistency(f, "a", iter(["a", "b"]), theta=None)
    np.testing.assert_allclose(out.jsd_samples, [0, np.log(2)])
    assert bind(f, None)("a") == {"a": 1}


def test_categorical_is_label_aligned():
    assert jsd_categorical({"red": 1, "blue": 2}, {"blue": 4, "red": 2}) == 0
    assert jsd_categorical({"left": 1}, {"right": 1}) == pytest.approx(np.log(2))
    assert jsd_categorical({"a": 2, "b": 1}, {"a": 2, "c": 1}) == pytest.approx(
        jsd_masses([2, 1, 0], [2, 0, 1])
    )
    assert categorical([1, 3]) == {0: 0.25, 1: 0.75}
    assert categorical([1, 3], ["x", "y"]) == {"x": 0.25, "y": 0.75}
    with pytest.raises(ValueError):
        categorical([0.2, 0.8], ["x", "x"])
    with pytest.raises(ValueError):
        jsd_categorical({"a": -1}, {"a": 2})
    with pytest.raises(TypeError):
        predictive_jsd({"a": 1}, [1])


def test_forecast_probabilities_are_not_sample_values():
    def classifier(x, theta):
        return theta[x["id"]]

    model = bind(classifier, [[0.8, 0.2], [0.2, 0.8]], transform=categorical)
    result = consistency(model, {"id": 0}, [{"id": 1}])
    assert result.mean == pytest.approx(jsd_masses([0.8, 0.2], [0.2, 0.8]))
    assert result.mean > 0
    assert jsd_samples([0.8, 0.2], [0.2, 0.8]) == 0


def test_class_scoring():
    assert brier_utility({"a": 1}, "a") == 1
    assert brier_utility({"a": 1}, "b") == 0
    assert brier_utility({"a": 0.25, "b": 0.75}, "b") == pytest.approx(0.9375)
    assert brier_utility({"a": 0.25, "b": 0.75}, "c") == pytest.approx(0.1875)


def test_different_families_and_one_shot_labels():
    def f(x, t):
        return {x: t, "other": 1 - t}

    def baseline(_):
        return {"red": 0.5, "blue": 0.5}

    evidence = evaluate_models(
        {"id": bind(f, 0.9), "constant": baseline},
        costs={"constant": 1, "id": 2},
        validation_inputs=iter(["red", "blue"]),
        observations=iter(["red", "blue"]),
        reference_input="red",
        input_samples=iter(["blue"]),
    )
    assert evidence["id"].accuracy == pytest.approx(0.99)
    assert evidence["constant"].accuracy == pytest.approx(0.75)
    assert rank_models(evidence, (1, 0, 0)).winners == ("id",)
    assert rank_models(evidence, (0, 0, 1)).winners == ("constant",)


def test_joint_gaussian_shift_and_dependence():
    p = multivariate_normal(mean=[0, 0], cov=np.eye(2))
    q = multivariate_normal(mean=[1, 0], cov=np.eye(2))
    # An independent nuisance coordinate contributes no divergence.
    expected = jsd_distributions(norm(), norm(1))
    assert predictive_jsd(p, q) == pytest.approx(expected, abs=0.01)
    assert predictive_jsd(p, q) == pytest.approx(predictive_jsd(q, p), abs=1e-12)
    assert predictive_jsd(p, p) == 0
    a = multivariate_normal(mean=[0, 0], cov=[[1, 0.9], [0.9, 1]])
    b = multivariate_normal(mean=[0, 0], cov=[[1, -0.9], [-0.9, 1]])
    assert predictive_jsd(a, b) > 0.15  # matching marginals, different dependence


def test_arbitrary_distribution_no_scipy_protocol():
    @dataclass
    class Coin:
        heads: float

    def f(x, t):
        return Coin(t[x])

    def report(a, b):
        return jsd_masses([a.heads, 1 - a.heads], [b.heads, 1 - b.heads])

    def utility(a, y):
        return a.heads if y == "H" else 1 - a.heads

    evidence = evaluate_models(
        {"A": bind(f, {"one": 0.3, "two": 0.9})},
        costs={"A": 2},
        validation_inputs=["one", "two"],
        observations=["T", "H"],
        reference_input="one",
        input_samples=["one", "two"],
        score=utility,
        divergence=report,
    )
    assert evidence["A"].accuracy == pytest.approx(0.8)
    assert evidence["A"].jsd_mean == pytest.approx(0.5 * report(Coin(0.3), Coin(0.9)))
    assert predictive_accuracy(
        f, ["one"], ["T"], theta={"one": 0.1}, score=utility
    ) == pytest.approx(0.9)


def test_monte_carlo_with_user_sampler():
    def sample(center, n, rng):
        return rng.normal(center, 1, n)

    def logs(center, values):
        return -0.5 * (values - center) ** 2 - 0.5 * np.log(2 * np.pi)

    result = jsd_monte_carlo(0.0, 1.0, sample=sample, log_prob=logs, n_samples=10000, seed=15)
    assert result == pytest.approx(0.11142, abs=0.005)
    with pytest.raises(ValueError, match="joint log density"):
        jsd_monte_carlo(0.0, 1.0, sample=sample, log_prob=lambda d, v: np.zeros((len(v), 2)))
    with pytest.raises(ValueError, match="invalid log"):
        jsd_monte_carlo(0.0, 1.0, sample=sample, log_prob=lambda d, v: v * np.nan)
    with pytest.raises(ValueError, match="positive"):
        jsd_monte_carlo(norm(), norm(), n_samples=0)


def test_joint_draws_preserve_event_structure():
    a = np.array([[-1, -1], [1, 1]])
    b = np.array([[-1, 1], [1, -1]])
    assert jsd_samples(a, b, bins=2) == pytest.approx(np.log(2))
    assert jsd_samples(a, np.vstack([a, a]), bins=2) == 0
    assert predictive_accuracy(lambda x: a, [0], [[1, 1]], atol=0.1) == 0.5
    with pytest.raises(ValueError, match="event dimension"):
        jsd_samples(a, b[:, :1])
    with pytest.raises(ValueError, match="observation shape"):
        predictive_accuracy(lambda x: a, [0], [1])


def test_multivariate_utility_is_task_defined():
    def model(x):
        return multivariate_normal(mean=x, cov=np.eye(2))

    with pytest.raises(ValueError, match="score="):
        predictive_accuracy(model, [[0, 0]], [[0, 0]])
    assert (
        predictive_accuracy(
            model, [[1, 2]], [[1, 2]], score=lambda d, y: np.exp(-np.linalg.norm(d.mean - y))
        )
        == 1
    )


def test_regression_compatibility():
    def f(x, t):
        return norm(t * x, 1)

    cases = ([1, 2], [2, 4])
    assert predictive_accuracy(f, *cases, theta=2) == pytest.approx(
        validate(f, *cases, theta=2).reliability
    )
    assert predictive_accuracy(lambda x: np.array([0.0, 1.0, 2.0]), [0], [1]) == pytest.approx(
        1 / 3
    )


@pytest.mark.parametrize("value", [np.inf, np.nan, -0.1, 1.2, [0.5]])
def test_callbacks_are_bounded(value):
    with pytest.raises(ValueError, match="JSD"):
        consistency(str, 1, [2], divergence=lambda a, b: value)
    with pytest.raises(ValueError, match="score"):
        predictive_accuracy(str, [1], [1], score=lambda a, b: value)


def test_factory_accepts_structured_inputs():
    res = select_model(
        lambda key: lambda x: {x[key]: 1},
        [{"key": "name"}],
        {"name": "ok"},
        [{"name": "ok"}, {"name": "missing"}],
    )
    assert res.best_score == pytest.approx(np.log(2) / 2)


def test_case_study_imports_still_work():
    from jsd_consistency import pipe, study
    from jsd_consistency.cases import pe_pipe

    assert pipe.fit_ls is pe_pipe.fit_ls
    assert study.published_evidence is pe_pipe.published_evidence
