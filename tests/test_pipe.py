from math import log

import numpy as np
import pytest

from jsd_consistency import consistency_front, evaluate_models, rank_models
from jsd_consistency.pipe import (
    FAMILIES,
    PRIORS,
    design,
    fit_bayes,
    fit_ls,
    operating_conditions,
)
from jsd_consistency.study import load_grab1, published_evidence, synthetic_data


@pytest.mark.parametrize(
    "dataset,condition,name,n",
    [
        (1, "OC1", "RPM (BI)", 6),
        (1, "OC2", "BG (BI)", 6),
        (2, "OC1", "RPM (BI)", 4),
        (2, "OC2", "NB2 (BI)", 4),
    ],
)
def test_two_step_published_shortlist(dataset, condition, name, n):
    e = published_evidence(dataset, condition)
    assert len(e) == n
    assert consistency_front(e) == (name,)
    assert {v.complexity for v in e.values()} == {3}
    if dataset == 1:
        assert min(v.accuracy for v in e.values()) >= 0.9 * max(v.accuracy for v in e.values())


def test_new_rule_is_separate():
    e = published_evidence(1, "OC1")
    assert rank_models(e, complexity_scale=3).winners == ("NB2 (BI)",)
    with pytest.raises(ValueError):
        published_evidence(3, "OC1")


def test_pipe_equations():
    p, t = 10.0, 293.0
    for f, extra in zip(
        FAMILIES,
        ([log(p) / t], [p**2 / t], [log(p)], [p / t], [log(p), log(p) / t]),
        strict=True,
    ):
        np.testing.assert_allclose(design(f, [p, t]), [1, 1 / t, *extra])
    beta = np.array([-37.0, 16620.0, -1149.0])
    assert design("RPM", [0.1, 293]) @ beta == pytest.approx(28.753140859556858)
    with pytest.raises(ValueError):
        design("RPM", [0.0, 293])


@pytest.mark.parametrize("condition,target", [("OC1", 10), ("OC2", 0.1)])
def test_condition_moments(condition, target):
    ref, x = operating_conditions(condition, 100000)
    np.testing.assert_equal(ref, [target, 293])
    assert x[:, 0].mean() == pytest.approx(target, rel=0.003)
    assert x[:, 0].std() / x[:, 0].mean() == pytest.approx(0.2, abs=0.003)
    assert 291 <= x[:, 1].min() < x[:, 1].max() <= 295


def test_original_layout_synthetic_fixture(tmp_path):
    csv = tmp_path / "input.csv"
    values = np.vstack([np.arange(300, 318), np.arange(1, 19), np.arange(20, 38)])
    np.savetxt(csv, values, delimiter=",", header="example header")
    data = load_grab1(csv)
    assert data.x_train.shape == (12, 2)
    np.testing.assert_equal(data.x_train[:, 0], [1, 4, 7, 10, 13, 16, 2, 5, 8, 11, 14, 17])
    np.testing.assert_equal(data.x_valid[:, 0], [3, 6, 9, 12, 15, 18])
    np.testing.assert_equal(data.x_valid[:, 1], values[0, 2::3])
    np.testing.assert_allclose(data.y_valid, values[2, 2::3] * log(10))
    np.savetxt(csv, values[:, :15], delimiter=",", header="example header")
    with pytest.raises(ValueError):
        load_grab1(csv)


@pytest.mark.parametrize("family", FAMILIES)
def test_calibrations(family):
    d = synthetic_data()
    a, b = d.x_train, d.y_train
    ls = fit_ls(family, a, b)
    x = design(family, a)
    np.testing.assert_allclose(x.T @ (x @ ls.coefficients - b), 0, atol=1e-8)
    assert fit_ls(family, a, b, scale="residual").sigma == pytest.approx(
        ls.sigma / np.sqrt(len(b) - x.shape[1])
    )
    posterior = fit_bayes(family, a, b, steps=20000, seed=3)
    assert posterior.draws.shape == (6000, x.shape[1])
    assert 0 < posterior.acceptance_rate < 1
    assert np.any(np.all(np.diff(posterior.draws, axis=0) == 0, axis=1))
    bounds = np.asarray(PRIORS[family])
    assert (posterior.draws >= bounds[:, 0]).all() and (posterior.draws <= bounds[:, 1]).all()
    np.testing.assert_array_equal(
        posterior.draws, fit_bayes(family, a, b, steps=20000, seed=3).draws
    )
    ref, inputs = operating_conditions("OC1", 8)
    e = evaluate_models(
        {"LS": ls, "BI": posterior},
        costs={"LS": x.shape[1], "BI": x.shape[1]},
        validation_inputs=d.x_valid,
        observations=d.y_valid,
        reference_input=ref,
        input_samples=inputs,
    )
    assert len(rank_models(e).models) == 2


def test_bad_calibration():
    d = synthetic_data()
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_ls("RPM", np.ones_like(d.x_train), d.y_train)
    with pytest.raises(ValueError, match="burn_in"):
        fit_bayes("NB1", d.x_train, d.y_train, burn_in=1)
    with pytest.raises(ValueError, match="bounds"):
        fit_bayes("BG", d.x_train, d.y_train, bounds=[[3, 2]])
