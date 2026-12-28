"""PE pipe data and reported summaries in Du, Karve & Mahadevan (2024)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np

from .decision import Evidence


def _rows(name: str) -> list[dict[str, str]]:
    with (
        files("jsd_consistency").joinpath("data").joinpath(name).open("r", encoding="utf8") as f
    ):
        return list(csv.DictReader(f))


def published_evidence(dataset: int, condition: str) -> dict[str, Evidence]:
    """Read the *reported* shortlist using Tables 3–4 or 6–7, without a refit.

    Blank consistency cells belong to screened-out models. No imputation.
    Uses the paper's labeling of the summary columns as JSD. Raw divergences
    cannot be reconstructed from rounded means and standard deviations.
    """
    if dataset not in (1, 2) or condition not in ("OC1", "OC2"):
        raise ValueError("expected dataset 1 or 2 and condition OC1 or OC2")
    results = {}
    for row in _rows("published.csv"):
        if int(row["dataset"]) != dataset or not row[condition + "_mean"]:
            continue
        key = f"{row['model']} ({row['calibration']})"
        results[key] = Evidence(
            float(row["reliability"]),
            int(row["parameters"]),
            float(row[condition + "_mean"]),
            float(row[condition + "_sd"]),
        )
    return results


@dataclass(frozen=True)
class PipeData:
    """Inputs ordered as [stress in MPa, temperature in K]. Outputs in ln(hours)."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_valid: np.ndarray
    y_valid: np.ndarray
    source: str


def synthetic_data(seed: int = 42) -> PipeData:
    """Generate an independent demonstration with the same sample counts."""
    rng = np.random.default_rng(seed)

    def draw(n):
        t = np.repeat([313.0, 333.0], n // 2)
        stress = rng.uniform(3.0, 10.0, n)
        y = -35.0 + 15600.0 / t - 950.0 * np.log(stress) / t + rng.normal(0, 0.35, n)
        return np.column_stack((stress, t)), y

    return PipeData(*draw(12), *draw(6), "Simulated PE pipe measurements")


def load_grab1(path: str | Path) -> PipeData:
    """Import the original notebook layout, one header and three rows of 18.

    Rows are Kelvin, MPa and log10(hours). In each group of three columns
    the third observation is reserved for validation as in the notebook.
    """
    a = np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8-sig")
    if a.shape != (3, 18) or not np.isfinite(a).all() or np.any(a[:2] <= 0):
        raise ValueError(
            "expected 3 rows of 18 finite values after header (K, MPa, log10 hours)"
        )
    x = a[[1, 0]].T
    y = a[2] * np.log(10.0)
    train = np.r_[0:18:3, 1:18:3]
    return PipeData(x[train], y[train], x[2::3], y[2::3], Path(path).name)
