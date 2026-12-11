import libreCalphad.models.energy as en
import libreCalphad.models.heat_capacity as hc
import numpy as np
from pycalphad import Database, calculate, variables as v
import pytest
from scipy.integrate import quad
import symengine as se
import sympy as sp


@pytest.mark.parametrize("site_ratio", [1, 3])
def test_volume_gibbs_matches_native_energy_and_thermal_derivatives(site_ratio):
    # A unary phase on one site and an Fe3C line compound on four occupied sites.
    sites = "1 1" if site_ratio == 1 else "2 3 1"
    constituents = "FE" if site_ratio == 1 else "FE:C"
    components = ["FE"] if site_ratio == 1 else ["FE", "C"]
    atoms = 1 if site_ratio == 1 else 4
    v0 = atoms * 7.5e-6
    database = Database(f"""
        ELEMENT FE BCC_A2 55.845 0 0 !
        ELEMENT C GRAPHITE 12.011 0 0 !
        TYPE_DEFINITION % SEQ * !
        PHASE TEST % {sites} !
        CONSTITUENT TEST :{constituents}: !
        PARAMETER G(TEST,{constituents};0) 298.15 0; 3000 N !
        PARAMETER V0(TEST,{constituents};0) 298.15 {v0:.15g}; 3000 N !
        PARAMETER VA(TEST,{constituents};0) 298.15 5E-5*T; 3000 N !
    """)
    temperature = sp.Symbol("T", positive=True)
    gibbs = en.volume_gibbs(v0 / atoms * sp.exp(5e-5 * temperature))
    entropy = -gibbs.diff(v.T)
    properties = {
        "GM": gibbs,
        "HM": gibbs + v.T*entropy,
        "SM": entropy,
        "CPM": -v.T*gibbs.diff(v.T, 2),
        "VM": gibbs.diff(v.P),
    }
    for t, p in [(450., 90000.), (850., 101325.), (1200., 2e7)]:
        for output, expression in properties.items():
            native = calculate(database, components, "TEST", T=t, P=p, output=output)
            value = float(expression.subs({v.T: t, v.P: p}))
            assert value == pytest.approx(native[output].values.item(), rel=1e-10, abs=1e-13)
            if p == 101325. and output != "VM":
                assert value == 0.


@pytest.mark.parametrize("volume", [0., -1e-5, np.inf, np.nan, True, "1e-6 + P", "a*T"])
def test_volume_gibbs_rejects_invalid_or_unbound_volume(volume):
    with pytest.raises(ValueError, match="[Mm]olar volume"):
        en.volume_gibbs(volume)


@pytest.mark.parametrize("scalar_type", [int, float, np.int64, np.float32, np.float64])
@pytest.mark.parametrize("temperature", [0, 300])
def test_einstein_entropy_reference_value(scalar_type, temperature):
    expected = 0 if temperature == 0 else (
        3 * float(v.R) * (1 / np.expm1(1.) - np.log1p(-np.exp(-1.)))
    )
    entropy = en._einstein_entropy(scalar_type(temperature), theta=300)

    assert np.isscalar(entropy)
    assert entropy == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "temperatures",
    [[], [0, 50, 300], (0, 50, 300), np.array([[0, 50], [300, 1500]])],
)
def test_einstein_entropy_arrays(temperatures):
    temperature_array = np.asarray(temperatures)
    expected = np.array(
        [en._einstein_entropy(float(temp), theta=300) for temp in temperature_array.flat]
    ).reshape(temperature_array.shape)

    entropy = en._einstein_entropy(temperatures, theta=300)

    assert isinstance(entropy, np.ndarray)
    assert entropy.shape == temperature_array.shape
    np.testing.assert_allclose(entropy, expected)


@pytest.mark.parametrize("theta", [100, 300])
def test_einstein_entropy_matches_gibbs_and_heat_capacity(theta):
    T = se.Symbol("T")
    gibbs = 3 * en.R * theta / 2 + 3 * en.R * T * se.log(1 - se.exp(-theta / T))
    entropy_from_gibbs = -gibbs.diff(T)
    for temp in theta * np.array([0.03, 0.2, 1.0, 5.0]):
        entropy = en._einstein_entropy(temp, theta)
        assert entropy == pytest.approx(
            float(entropy_from_gibbs.subs({T: temp})), rel=1e-10, abs=1e-14
        )
        step = temp * 1e-5
        capacity = temp * (
            en._einstein_entropy(temp + step, theta)
            - en._einstein_entropy(temp - step, theta)
        ) / (2 * step)
        assert capacity == pytest.approx(hc._einstein_Cp(temp, theta), rel=1e-7)


def test_einstein_entropy_zero_and_low_temperature_limits():
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        entropy = en._einstein_entropy([0, 1e-6, 0.3, 3, 30], theta=300)

    assert np.all(np.isfinite(entropy))
    assert entropy[0] == entropy[1] == entropy[2] == 0
    assert np.all(np.diff(entropy) >= 0)
    # For theta/T >> 1, S approaches 3R*(theta/T + 1)*exp(-theta/T).
    assert entropy[3] == pytest.approx(3 * en.R * 101 * np.exp(-100), rel=1e-12, abs=0)


def test_einstein_entropy_high_temperature_limit():
    temperature, theta = 3e14, 300
    entropy = en._einstein_entropy(temperature, theta)

    assert entropy == pytest.approx(
        3 * en.R * (1 + np.log(temperature / theta)), rel=1e-12
    )


@pytest.mark.parametrize("theta", [0, -300, np.nan, np.inf])
def test_einstein_entropy_rejects_invalid_theta(theta):
    with pytest.raises(ValueError, match="theta must be finite and positive"):
        en._einstein_entropy(300, theta)


@pytest.mark.parametrize("temperature", [-1, np.nan, np.inf])
def test_einstein_entropy_rejects_invalid_temperatures(temperature):
    with pytest.raises(ValueError, match="temperatures must be finite and nonnegative"):
        en._einstein_entropy([300, temperature], theta=300)


@pytest.mark.parametrize(
    "beta,p,Tc", [(2, 0.37, 1000), (0.7, 0.25, 67), (0, 0.37, 1000), (-2, 0.25, 67)]
)
@pytest.mark.parametrize("ratio", [0, 0.3, 1, 1.5])
def test_xiong_gibbs_scalar_matches_symbolic(beta, p, Tc, ratio):
    temperature = float(ratio * Tc)
    expression = en._xiong_gibbs(temperature, beta, p, Tc, ret_expr=True)
    expected = float(expression.subs({v.T: temperature}))

    actual = en._xiong_gibbs(temperature, beta, p, Tc)

    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("container", [list, np.array])
def test_xiong_gibbs_array_matches_symbolic(container):
    temperatures = [0, 300, 1000, 1500]
    expected = [
        float(en._xiong_gibbs(temp, 2, 0.37, 1000, ret_expr=True).subs({v.T: temp}))
        for temp in temperatures
    ]

    actual = en._xiong_gibbs(container(temperatures), beta=2, p=0.37, Tc=1000)

    assert isinstance(actual, np.ndarray)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "function", [en._xiong_gibbs, en._xiong_entropy, en._xiong_enthalpy]
)
@pytest.mark.parametrize(
    "beta,p,Tc", [(2, 0.37, 1000), (0.7, 0.25, 67), (0, 0.25, 67)]
)
def test_xiong_magnetic_ground_state_zero_limits(function, beta, p, Tc):
    # The former nonzero Gibbs offset is not part of this ground-state reference.
    assert function(0, beta=beta, p=p, Tc=Tc) == 0
    np.testing.assert_array_equal(function(np.array([0.0]), beta, p, Tc), [0])
    low_gibbs = en._xiong_gibbs(0, beta, p, Tc, ret_expr=True)
    low_entropy = -low_gibbs.diff(v.T)
    low_enthalpy = low_gibbs + v.T * low_entropy
    for expression in (low_gibbs, low_entropy, low_enthalpy):
        assert float(expression.subs({v.T: 0})) == 0


@pytest.mark.parametrize(
    "beta,p,Tc", [(2, 0.37, 1000), (0.7, 0.25, 67), (0, 0.37, 1000)]
)
def test_xiong_energies_match_gibbs_derivatives(beta, p, Tc):
    for ratio in (0.03, 0.3, 0.8, 1, 1.001, 1.5, 5):
        temperature = float(ratio * Tc)
        gibbs = en._xiong_gibbs(temperature, beta, p, Tc, ret_expr=True)
        entropy = -gibbs.diff(v.T)
        enthalpy = gibbs + v.T * entropy
        capacity = -v.T * gibbs.diff(v.T, 2)
        substitutions = {v.T: temperature}
        assert en._xiong_entropy(temperature, beta, p, Tc) == pytest.approx(
            float(entropy.subs(substitutions)), rel=1e-12, abs=1e-12
        )
        assert en._xiong_enthalpy(temperature, beta, p, Tc) == pytest.approx(
            float(enthalpy.subs(substitutions)), rel=1e-12, abs=1e-12
        )
        expected_capacity = hc._xiong_Cp(temperature, beta=beta, p=p, Tc=Tc)
        assert float(capacity.subs(substitutions)) == pytest.approx(
            expected_capacity, rel=1e-12, abs=1e-12
        )
        assert float(enthalpy.diff(v.T).subs(substitutions)) == pytest.approx(
            expected_capacity, rel=1e-12, abs=1e-12
        )
        if ratio != 1:
            step = temperature * 1e-5
            entropy_slope = (
                en._xiong_entropy(temperature + step, beta, p, Tc)
                - en._xiong_entropy(temperature - step, beta, p, Tc)
            ) / (2 * step)
            enthalpy_slope = (
                en._xiong_enthalpy(temperature + step, beta, p, Tc)
                - en._xiong_enthalpy(temperature - step, beta, p, Tc)
            ) / (2 * step)
            assert temperature * entropy_slope == pytest.approx(
                expected_capacity, rel=1e-6, abs=1e-10
            )
            assert enthalpy_slope == pytest.approx(
                expected_capacity, rel=1e-6, abs=1e-10
            )


def _xiong_transition_jumps(beta, p, Tc):
    """Independent analytic high-minus-low H/S endpoint differences."""
    amplitude = hc.R * np.log(beta + 1)
    denominator = 0.33471979 + 0.49649686 * (1 / p - 1)
    coefficient = 0.63570895 * (1 / p - 1)
    low_enthalpy = amplitude * Tc / denominator * (
        coefficient * (1 / 2 + 1 / 15 + 1 / 40 + 1 / 77)
    )
    high_enthalpy = amplitude * Tc / denominator * (
        0.38438376 / p - 1 / 3 - 1 / 30 - 1 / 85 - 1 / 168
    )
    low_entropy = 2 * amplitude / denominator * (
        coefficient * (1 / 3 + 1 / 27 + 1 / 75 + 1 / 147)
    )
    high_entropy = amplitude * (
        1 - 2 / denominator * (1 / 7 + 1 / 63 + 1 / 175 + 1 / 343)
    )
    return high_enthalpy - low_enthalpy, high_entropy - low_entropy


@pytest.mark.parametrize(
    "beta,p,Tc", [(2, 0.37, 1000), (0.7, 0.25, 67), (0, 0.37, 1000)]
)
def test_xiong_energies_match_integrated_heat_capacity(beta, p, Tc):
    # Ground-state integrals plus explicit native H/S jumps when crossing Tc.
    # Branchwise Cp does not encode those jumps as a delta contribution.
    for ratio in (0.01, 0.3, 0.8, 1, 1.001, 1.5, 5, 10):
        temperature = float(ratio * Tc)

        def capacity(temp):
            return hc._xiong_Cp(float(temp), beta=beta, p=p, Tc=Tc)

        boundaries = [0, temperature] if ratio <= 1 else [0, Tc, temperature]
        intervals = list(zip(boundaries[:-1], boundaries[1:]))
        expected_enthalpy = sum(
            quad(capacity, left, right, epsabs=1e-10, epsrel=1e-12)[0]
            for left, right in intervals
        )
        expected_entropy = sum(
            quad(
                lambda temp: capacity(temp) / temp,
                left,
                right,
                epsabs=1e-12,
                epsrel=1e-12,
            )[0]
            for left, right in intervals
        )
        if ratio > 1:
            delta_H, delta_S = _xiong_transition_jumps(beta, p, Tc)
            expected_enthalpy += delta_H
            expected_entropy += delta_S
        expected_gibbs = expected_enthalpy - temperature * expected_entropy
        assert en._xiong_entropy(temperature, beta, p, Tc) == pytest.approx(
            expected_entropy, rel=0, abs=1e-10
        )
        assert en._xiong_enthalpy(temperature, beta, p, Tc) == pytest.approx(
            expected_enthalpy, rel=0, abs=1e-8
        )
        assert en._xiong_gibbs(temperature, beta, p, Tc) == pytest.approx(
            expected_gibbs, rel=0, abs=1e-8
        )


@pytest.mark.parametrize("p", [0.25, 0.37])
def test_xiong_transition_retains_explicit_native_branch_jumps(p):
    beta, Tc = 2, 1000
    # Evaluate both branch expressions at exactly Tc, not across a finite step.
    low = en._xiong_gibbs(Tc, beta, p, Tc, ret_expr=True)
    high = en._xiong_gibbs(Tc + 1, beta, p, Tc, ret_expr=True)
    delta_H, delta_S = _xiong_transition_jumps(beta, p, Tc)
    delta_G = float((high - low).subs({v.T: Tc}))
    entropy_jump = float((low.diff(v.T) - high.diff(v.T)).subs({v.T: Tc}))
    assert entropy_jump == pytest.approx(delta_S, rel=0, abs=1e-12)
    assert delta_G == pytest.approx(delta_H - Tc * delta_S, rel=0, abs=1e-10)
    assert en._xiong_gibbs(Tc, beta, p, Tc) == pytest.approx(
        float(low.subs({v.T: Tc})), rel=0, abs=1e-12
    )


@pytest.mark.parametrize("beta", [0, -0.5, -1, -2])
def test_xiong_nonpositive_magnetic_moment_has_no_energy_or_entropy(beta):
    temperatures = np.array([0., 500., 1000., 1500.])
    for function in (en._xiong_gibbs, en._xiong_enthalpy, en._xiong_entropy):
        np.testing.assert_array_equal(function(temperatures, beta, 0.37, 1000.), 0.)
    for temperature in temperatures:
        assert en._xiong_gibbs(float(temperature), beta, 0.37, 1000., ret_expr=True) == 0


@pytest.mark.parametrize("container", [list, np.array])
def test_xiong_entropy_and_enthalpy_array_identity(container):
    temperatures = container([0.0, 300.0, 1000.0, 1500.0])
    entropy = en._xiong_entropy(temperatures, 2, 0.37, 1000)
    enthalpy = en._xiong_enthalpy(temperatures, 2, 0.37, 1000)
    gibbs = en._xiong_gibbs(temperatures, 2, 0.37, 1000)

    np.testing.assert_allclose(enthalpy, gibbs + np.asarray(temperatures) * entropy)
    for index, temperature in enumerate(temperatures):
        assert entropy[index] == pytest.approx(
            en._xiong_entropy(float(temperature), 2, 0.37, 1000)
        )
        assert enthalpy[index] == pytest.approx(
            en._xiong_enthalpy(float(temperature), 2, 0.37, 1000)
        )


@pytest.mark.parametrize("p", [0.25, 0.37])
def test_xiong_entropy_low_and_high_temperature_limits(p):
    beta, Tc = 2, 1000
    amplitude = en.R * np.log(beta + 1)
    denominator = 0.33471979 + 0.49649686 * (1 / p - 1)
    ratio = 1e-4
    expected_low = (
        2 * amplitude * 0.63570895 * (1 / p - 1) / denominator * ratio**3 / 3
    )
    assert en._xiong_entropy(ratio * Tc, beta, p, Tc) == pytest.approx(
        expected_low, rel=1e-12, abs=0
    )
    assert en._xiong_entropy(1e6 * Tc, beta, p, Tc) == pytest.approx(
        amplitude, rel=1e-12
    )
    expected_high_enthalpy = amplitude * 0.38438376 * Tc / (p * denominator)
    assert en._xiong_enthalpy(100 * Tc, beta, p, Tc) == pytest.approx(
        expected_high_enthalpy, rel=1e-10
    )


def test_symbolic_gibbs():
    T, a = se.symbols("T a")
    Cp_f = a * T
    temp_bounds = (0, 1000)
    gibbs = en._symbolic_gibbs(100, [2], Cp_f, temp_bounds, ret_expr=True)
    assert np.isclose(gibbs.subs([T, a], [100, 2]), -10000)
    gibbs = en._symbolic_gibbs(100, [2], Cp_f, temp_bounds)
    assert np.isclose(gibbs, -10000)
    gibbs = en._symbolic_gibbs([0, 100], [2], Cp_f, temp_bounds)
    assert np.isclose(np.sum(gibbs), -10000)


def test_create_espei_custom_refstate_stable_offset():
    model_dict = {
        "offset": {"enthalpy": [477.094, "fix"], "entropy": [9.77906, "fix"]}
    }
    gibbs = en.create_espei_custom_refstate_stable(model_dict)
    assert np.isclose(
        float(gibbs.subs(se.Symbol("T"), 300)), 477.094 - 9.77906 * 300
    )


def test_create_espei_custom_refstate_rejects_numerical_debye():
    models = {"debye": {"theta": [300, "fix"]}}

    with pytest.raises(NotImplementedError, match="Debye Gibbs.*not implemented"):
        en.create_espei_custom_refstate_stable(models)


def test_melt_reference_state_matches_fitted_capacity_and_is_smooth():
    models = {
        "einstein": {"theta": [300, "fix"]},
        "symbolic_LT": {
            "expression": "a*T",
            "temp_bounds": [0, 1811],
            "a": [0.005, "fix"],
        },
        "melt": {
            "T_melt": [1811, "fix"],
            "a": [46 - 3 * hc.R, "fix"],
            "b": [1e20, "fix"],
            "c": [-1e39, "fix"],
        },
    }
    T = se.Symbol("T")
    custom = en.create_espei_custom_refstate_stable(models)
    capacity = -T * custom.diff(T, 2)
    for temperature in (1900, 3000, 9000):
        expected = 46 - 3 * hc.R + 1e20 * temperature**-6 - 1e39 * temperature**-12
        assert np.isclose(float(capacity.subs({T: temperature})), expected, rtol=1e-5)
    assert np.isclose(
        float(custom.subs({T: 1811 - 1e-4})),
        float(custom.subs({T: 1811 + 1e-4})),
        atol=1,
    )
    assert np.isclose(
        float(custom.diff(T).subs({T: 1811 - 1e-4})),
        float(custom.diff(T).subs({T: 1811 + 1e-4})),
        atol=0.01,
    )
