"""Candidate contracts and fit-only adapters, separate from assessment export."""

from libreCalphad.fitting.candidate import (
    CandidateFit,
    FitObjective,
    FitOutcome,
    OptimizerDiagnostics,
)
from libreCalphad.fitting.heat_capacity import fit_heat_capacity_candidate
from libreCalphad.fitting.diagnostics import build_fit_diagnostics
from libreCalphad.fitting.persistence import load_candidate_snapshot, save_candidate
from libreCalphad.fitting.benchmark import benchmark_heat_capacity_fits
from libreCalphad.fitting.energy_baseline import (
    prepare_fixed_energy_models, evaluate_twostate_baseline,
)

__all__ = [
    "CandidateFit", "FitObjective", "FitOutcome", "OptimizerDiagnostics",
    "fit_heat_capacity_candidate", "build_fit_diagnostics", "save_candidate",
    "load_candidate_snapshot",
    "benchmark_heat_capacity_fits",
    "prepare_fixed_energy_models", "evaluate_twostate_baseline",
]
