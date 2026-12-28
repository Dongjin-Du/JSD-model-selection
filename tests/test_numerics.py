import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon
from scipy.stats import bernoulli, cauchy, norm, uniform

from jsd_consistency import (
    Evidence,
    consistency,
    jsd_distributions,
    jsd_masses,
    jsd_samples,
    jsd_samples_kde,
    plot_jsd,
    plot_ranking,
    plot_selection,
    plot_weights,
    rank_models,
    select_model,
    weight_sweep,
)


def test_jsd_is_divergence():
    a, b = [0, 1, 2, 3], [1, 1, 0, 2]
    assert jsd_masses(a, b) == pytest.approx(jensenshannon(a, b) ** 2)
    assert jsd_masses([1, 0], [0, 2]) == pytest.approx(np.log(2))
    assert jsd_masses([1, 1], [2, 2]) == 0
    assert jsd_samples([0, 0, 1], [0, 1, 1, 1], bins=2) == pytest.approx(
        jsd_masses([2, 1], [1, 3])
    )
    assert jsd_samples([1], [1, 1]) == 0
    r = consistency(lambda x: np.array([1, 2, x]), 0.0, iter([0.0, 1.0]))
    np.testing.assert_allclose(r.js_distances**2, r.jsd_samples)


def test_distribution_accuracy():
    assert jsd_distributions(norm(), norm(1)) == pytest.approx(0.11142148, abs=2e-6)
    assert jsd_distributions(cauchy(), cauchy()) == 0
    assert jsd_distributions(norm(scale=1e-8), norm(1000)) == pytest.approx(np.log(2), abs=1e-5)
    assert jsd_distributions(bernoulli(0.3), bernoulli(0.8)) == pytest.approx(
        jsd_masses([0.7, 0.3], [0.2, 0.8])
    )
    assert jsd_distributions(uniform(), uniform(0.5)) == pytest.approx(
        0.5 * np.log(2), abs=1e-5
    )


def test_pdf_fallback():
    class Rectangle:
        def __init__(self, loc):
            self.loc = loc

        def pdf(self, x):
            return ((x >= self.loc) & (x <= self.loc + 1)).astype(float)

        def support(self):
            return self.loc, self.loc + 1

    assert jsd_distributions(Rectangle(0), Rectangle(0.25)) == pytest.approx(0.25 * np.log(2))


@pytest.mark.parametrize(
    "a,b", [([], []), ([1, 2], [1]), ([0], [0]), ([1, -1], [1, 1]), ([np.nan], [1])]
)
def test_invalid_masses(a, b):
    with pytest.raises(ValueError):
        jsd_masses(a, b)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="KDE"):
        jsd_samples_kde([1, 1], [2, 2])
    with pytest.raises(ValueError):
        jsd_distributions(norm(), norm(), n_grid=0)
    with np.errstate(invalid="ignore"), pytest.raises(ValueError):
        jsd_distributions(norm(scale=0), norm())
    with pytest.raises(ValueError, match="unique"):
        select_model(lambda: lambda x: norm(), [{}, {}], 0, [0])


def test_constant_plots_and_labels():
    def factory(slope):
        return lambda x: norm(x * slope)

    q = select_model(factory, [{"slope": 0}, {"slope": 1}], 0, [0, 1, 2])
    f = plot_selection(q)
    assert [s.get_text() for s in f.axes[1].texts] == [f"{c.score:.4f}" for c in q.candidates]
    plot_jsd({"constant": q.candidates[0].consistency_result})
    e = {"x": Evidence(0.2, 1, 0.1, 0.03), "y": Evidence(0.4, 2, 0.2, 0.1)}
    plot_ranking(rank_models(e))
    plot_weights(weight_sweep(e, steps=4))
    plt.close("all")


def test_plot_files(tmp_path):
    from jsd_consistency import plot_rul_families

    def model(x):
        return norm(x, 0.5)

    grid = np.linspace(-0.2, 0.8, 10)
    data = consistency(model, 0, grid)
    plot_jsd({"normal": data}, save_path=tmp_path / "js.png")
    plot_rul_families(model, 0, grid, save_path=tmp_path / "family.png")
    for file in ("js.png", "family.png"):
        assert (tmp_path / file).stat().st_size > 100
    plt.close("all")
