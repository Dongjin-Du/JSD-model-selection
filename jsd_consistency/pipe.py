"""Compatibility imports for the PE pipe case study (v0.3)."""

from .cases.pe_pipe.models import (
    FAMILIES,
    PRIORS,
    GaussianPipe,
    PosteriorPipe,
    design,
    fit_bayes,
    fit_ls,
    operating_conditions,
)

__all__ = [
    "FAMILIES",
    "PRIORS",
    "GaussianPipe",
    "PosteriorPipe",
    "design",
    "fit_ls",
    "fit_bayes",
    "operating_conditions",
]
