"""Probabilistic validation, Jensen–Shannon consistency and model selection."""

from .core import ConsistencyResult, bind, consistency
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
from .divergence import (
    categorical,
    jsd_categorical,
    jsd_distributions,
    jsd_masses,
    jsd_monte_carlo,
    jsd_samples,
    jsd_samples_kde,
    predictive_jsd,
)
from .plot import (
    plot_jsd,
    plot_predictive_families,
    plot_ranking,
    plot_rul_families,
    plot_selection,
    plot_weights,
)
from .selection import ModelCandidate, SelectionResult, select_model
from .validation import (
    Validation,
    brier_utility,
    evaluate_models,
    predictive_accuracy,
    validate,
)

__version__ = "0.4.0"
__all__ = [
    "bind",
    "brier_utility",
    "categorical",
    "jsd_categorical",
    "jsd_monte_carlo",
    "predictive_jsd",
    "plot_predictive_families",
    "predictive_accuracy",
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
