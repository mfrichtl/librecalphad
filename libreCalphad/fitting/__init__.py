"""Candidate contracts and fit-only adapters, separate from assessment export."""

from libreCalphad.fitting.candidate import (
    CandidateFit,
    FitObjective,
    FitOutcome,
    OptimizerDiagnostics,
)
from libreCalphad.fitting.heat_capacity import fit_heat_capacity_candidate
from libreCalphad.fitting.diagnostics import build_fit_diagnostics
from libreCalphad.fitting.persistence import save_candidate
from libreCalphad.fitting.benchmark import benchmark_heat_capacity_fits

__all__ = [
    "CandidateFit", "FitObjective", "FitOutcome", "OptimizerDiagnostics",
    "fit_heat_capacity_candidate", "build_fit_diagnostics", "save_candidate",
    "benchmark_heat_capacity_fits",
]
