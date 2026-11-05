"""Cp compatibility with native pycalphad Xiong Gibbs, not published-formula approval.

Use constant beta and one positive TC or NT on explicit one-atom unary mappings.
Compare positive temperatures only: a native T=0 Gibbs limit is not inferred.
These tests do not replace the independent internal G/H/S consistency regressions.
"""

from copy import deepcopy

import numpy as np
import pandas as pd
from pycalphad import Database, Model, variables as v
import pytest
import sympy as sp

from libreCalphad.fitting import fit_heat_capacity_candidate
from libreCalphad.models import heat_capacity as hc


CASES = [
    pytest.param("Tc", 1043., 0.37, 2.22, [1., 3.], id="bcc-TC"),
    pytest.param("Tn", 67., 0.25, 0.7, [1., 1.], id="fcc-NT"),
    pytest.param("Tc", 1043., 0.37, 0., [1., 3.], id="zero-beta-TC"),
    pytest.param("Tn", 67., 0.25, 0., [1., 1.], id="zero-beta-NT"),
]


def native_magnetic_cp(key, critical, p, beta, site_ratios, temperatures):
    """Differentiate the actual native Gibbs branches on a strictly unary phase."""
    db = Database()
    db.elements.update(["FE", "VA"])
    db.species.update([v.Species("FE"), v.Species("VA")])
    db.add_phase("MAG", {"ihj_magnetic_structure_factor": p,
                         "ihj_magnetic_afm_factor": 0.}, site_ratios)
    db.add_phase_constituents("MAG", [["FE"], ["VA"]])
    db.add_parameter("BMAGN", "MAG", [["FE"], ["VA"]], 0, beta)
    db.add_parameter({"Tc": "TC", "Tn": "NT"}[key], "MAG", [["FE"], ["VA"]],
                     0, critical)
    model = Model(db, ["FE", "VA"], "MAG")
    gibbs = model.models["mag"].subs({symbol: 1 for symbol in model.site_fractions})
    gibbs = sp.piecewise_fold(sp.sympify(gibbs))
    temperature = next((s for s in gibbs.free_symbols if str(s) == "T"), sp.Symbol("T"))
    # Expand BEFORE differentiation: cancel T*(1/T) analytically rather than
    # subtracting large floating derivatives when low-T Cp is nearly zero.
    def capacity(branch):
        return -temperature * sp.diff(sp.expand(branch), temperature, 2)
    if isinstance(gibbs, sp.Piecewise):
        cp = sp.Piecewise(*[(capacity(branch), condition) for branch, condition in gibbs.args])
    else:
        cp = capacity(gibbs)
    assert cp.free_symbols <= {temperature}
    return np.array([float(cp.subs(temperature, float(t))) for t in temperatures])


@pytest.mark.parametrize("key,critical,p,beta,site_ratios", CASES)
@pytest.mark.parametrize("container", ["scalar", "list", "array"])
@pytest.mark.parametrize("common_R", [False, True], ids=["declared-R-conversion", "common-R"])
def test_xiong_cp_matches_native_gibbs_derivatives(
    key, critical, p, beta, site_ratios, container, common_R, monkeypatch,
):
    temperatures = np.unique(np.concatenate((
        critical*np.geomspace(0.001, 100., 101),
        critical*np.array([0.5, 0.999999, 1., 1.000001, 1.5, 2.]),
    )))
    expected_native = native_magnetic_cp(key, critical, p, beta, site_ratios, temperatures)
    native_R = float(v.R)
    if common_R:
        monkeypatch.setattr(hc, "R", native_R)
    parameters = {"beta": beta, "p": p, key: critical}
    before = deepcopy(parameters)
    if container == "scalar":
        actual = np.array([hc._xiong_Cp(float(t), **parameters) for t in temperatures])
    else:
        data = temperatures.tolist() if container == "list" else temperatures.copy()
        actual = hc._xiong_Cp(data, **parameters)
    assert np.all(np.isfinite(actual))
    # R differs in the installed engines. This explicit conversion tests formula
    # equivalence, not unconverted numerical equality or experimental molar basis.
    np.testing.assert_allclose(actual, expected_native*(hc.R/native_R),
                               rtol=1e-12, atol=1e-12)
    assert parameters == before


@pytest.mark.parametrize("key,critical,p,beta,site_ratios", CASES[:2])
def test_all_fixed_candidate_uses_native_compatible_magnetic_cp(
    key, critical, p, beta, site_ratios,
):
    temperatures = critical*np.array([0.1, 0.5, 0.999999, 1., 1.000001, 1.5, 3.])
    expected = native_magnetic_cp(key, critical, p, beta, site_ratios, temperatures)
    expected *= hc.R/float(v.R)
    models = {"xiong": {"beta": [beta, "fix"], "p": [p, "fix"], key: [critical, "fix"]}}
    original = deepcopy(models)
    candidate = fit_heat_capacity_candidate(
        pd.DataFrame({"temperature": temperatures, "Cp": expected}), models,
        normalization_basis="synthetic one-atom unary molar basis; explicit native-R conversion",
    )
    assert candidate.outcome == "not_optimized"
    assert not candidate.optimizer.performed
    np.testing.assert_allclose(candidate.predictions, expected, rtol=1e-12, atol=1e-12)
    assert candidate.objective_value < 1e-12
    assert candidate.coefficients["xiong"] == {"beta": beta, "p": p, key: critical}
    assert models == original
