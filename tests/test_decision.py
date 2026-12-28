from math import hypot, log

import numpy as np
import pytest
from scipy.stats import norm, randint

from jsd_consistency import (
    Evidence,
    Weights,
    consistency_front,
    evaluate_models,
    rank_models,
    validate,
    weight_sweep,
)
from jsd_consistency.validation import Validation


@pytest.fixture
def panel():
    return {
        "accurate": Evidence(0.95, 5, 0.35, 0.14),
        "small": Evidence(0.63, 1, 0.2, 0.08),
        "stable": Evidence(0.57, 4, 0.03, 0.02),
    }


@pytest.mark.parametrize(
    "weights,expected", [((1, 0, 0), "accurate"), ((0, 2, 0), "small"), ((0, 0, 10), "stable")]
)
def test_axes(panel, weights, expected):
    assert rank_models(panel, weights).winners == (expected,)


def test_formula_and_contributions(panel):
    r = rank_models(panel, Weights(5, 2, 3), complexity_scale=3)
    assert r.weights == pytest.approx((0.5, 0.2, 0.3))
    for m in r.models:
        v = panel[m.label]
        expected = (
            0.5 * v.accuracy,
            0.2 * 3 / (3 + v.complexity),
            0.3 * (1 - hypot(v.jsd_mean, v.jsd_std) / log(2)),
        )
        assert m.contributions == pytest.approx(expected)
        assert m.score == pytest.approx(sum(expected))
        assert 0 <= m.score <= 1
        assert m.label in r.summary()
    assert r.models == rank_models(panel, (0.5, 0.2, 0.3), complexity_scale=3).models


def test_threshold_and_new_candidates(panel):
    a = rank_models(panel, min_accuracy=0.63)
    assert a.excluded == ("stable",)
    assert "stable" in a.summary()
    assert all(rank_models({m.label: m.evidence}).models[0] == m for m in a.models)
    with pytest.raises(ValueError, match="no candidate"):
        rank_models(panel, min_accuracy=1)


def test_ties_and_tradeoffs():
    a = Evidence(0.5, 2, 0.1, 0.1)
    b = Evidence(0.5, 2, 0.2, 0)
    assert rank_models({"b": b, "a": a}, (1, 0, 0)).winners == ("a", "b")
    assert consistency_front({"b": b, "a": a, "worse": Evidence(0.9, 1, 0.3, 0.1)}) == (
        "b",
        "a",
    )


def test_simplex(panel):
    sweep = weight_sweep(panel, steps=10)
    assert len(sweep) == 66
    assert len(set(s.weights for s in sweep)) == 66
    assert all(sum(s.weights) == pytest.approx(1) for s in sweep)
    assert set.union(*(set(s.winners) for s in sweep)) == set(panel)


@pytest.mark.parametrize(
    "weights", [(1, 1), (-1, 1, 1), (0, 0, 0), (np.nan, 0, 1), (1, np.inf, 1)]
)
def test_invalid_weights(panel, weights):
    with pytest.raises(ValueError, match="weights"):
        rank_models(panel, weights)


@pytest.mark.parametrize(
    "values",
    [
        (1.1, 1, 0.1, 0),
        (0.5, -1, 0.1, 0),
        (0.5, 2, 0.9, 0),
        (0.6, 3, 0, 0.1),
        (0.6, 3, 0.2, -0.01),
    ],
)
def test_invalid_evidence(values):
    with pytest.raises(ValueError):
        Evidence(*values)


def test_zero_and_maximum_utility():
    assert rank_models({"a": Evidence(1, 0, 0, 0)}).models[0].score == pytest.approx(1)
    assert Evidence(0, 2, log(2), 0).utilities().robustness == 0
    assert Weights(1e308, 1e308, 1e308).normalized() == pytest.approx([1 / 3] * 3)


@pytest.mark.parametrize("scale", [0, -1, np.nan, np.inf])
def test_bad_scale(panel, scale):
    with pytest.raises(ValueError):
        rank_models(panel, complexity_scale=scale)


def test_reliability_open_interval():
    cases = [-10.0, 0.0, 10.0]
    result = validate(lambda x: np.array([x - 1, x, x + 1]), cases, cases)
    np.testing.assert_allclose(result.probabilities, [1 / 3, 0, 1 / 3])
    assert result.reliability == pytest.approx(2 / 9)
    assert result.sse == 0
    assert validate(lambda x: randint(0, 5), [0], [2], rtol=0.5).reliability == pytest.approx(
        0.2
    )
    assert validate(lambda x: norm(), [0], [0], atol=1).reliability == pytest.approx(
        0.682689492
    )


def test_criteria():
    y = np.arange(1.0, 7.0)
    v = Validation(y, y + 0.5, np.ones(6))
    scores = v.criteria(3)
    assert scores["aicc"] == pytest.approx(6 * log(1.5) + 18)
    assert scores["bic"] == pytest.approx(6 * log(1.5) + 3 * log(6))
    assert scores["mdl"] == pytest.approx(6 * log(0.5) + 3 * log(16.0) + log(6))
    case2 = Validation(y, np.ones(6), np.ones(6)).criteria(3)
    assert case2["mdl"] == pytest.approx(log(6))
    with pytest.raises(ValueError):
        v.criteria(5)


def test_compare_one_shot_iterators():
    models = {"constant": lambda x: norm(1, 0.2), "linear": lambda x: norm(x, 0.2)}
    args = dict(
        models=models,
        costs={"constant": 1, "linear": 2},
        validation_inputs=iter([1, 2, 3]),
        observations=[1, 2, 3],
        reference_input=1.0,
        input_samples=iter([1, 2, 3]),
    )
    e = evaluate_models(**args)
    assert e["linear"].accuracy > e["constant"].accuracy
    assert e["constant"].jsd_mean == 0
    assert rank_models(e, (1, 0, 0)).winners == ("linear",)
    assert rank_models(e, (0, 0, 1)).winners == ("constant",)


def test_reject_invalid_inputs():
    with pytest.raises(ValueError, match="same nonempty label"):
        evaluate_models(
            {},
            costs={},
            validation_inputs=[],
            observations=[],
            reference_input=0,
            input_samples=[],
        )
    with pytest.raises(ValueError, match="lengths"):
        validate(lambda x: norm(), [], [1])
    with pytest.raises(ValueError, match="tolerances"):
        validate(lambda x: norm(), [0], [1], rtol=-1)
