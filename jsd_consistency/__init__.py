"""Probabilistic validation, Jensen–Shannon consistency and model selection."""

from .core import ConsistencyResult, consistency
from .decision import (
    Evidence,
    RankedModel,
    Ranking,
    Utilities,
    Weights,
    consistency_front,
    rank_models,
    weight_sweep,
)
from .divergence import jsd_distributions, jsd_masses, jsd_samples, jsd_samples_kde
from .plot import plot_jsd, plot_ranking, plot_rul_families, plot_selection, plot_weights
from .selection import ModelCandidate, SelectionResult, select_model
from .validation import Validation, evaluate_models, validate

__version__ = "0.3.0"
__all__ = [
    "ConsistencyResult",
    "Evidence",
    "ModelCandidate",
    "RankedModel",
    "Ranking",
    "SelectionResult",
    "Utilities",
    "Validation",
    "Weights",
    "consistency",
    "consistency_front",
    "evaluate_models",
    "jsd_distributions",
    "jsd_masses",
    "jsd_samples",
    "jsd_samples_kde",
    "plot_jsd",
    "plot_ranking",
    "plot_rul_families",
    "plot_selection",
    "plot_weights",
    "rank_models",
    "select_model",
    "validate",
    "weight_sweep",
]
