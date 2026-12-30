"""Etapa 2: validación con lo publicado por Park y Paulay.

Tabla 4.1 (p. 75), Ejemplo 4.1 (p. 71-72), p. 79 y Ejemplo 4.2 (p. 80-82).
"""

import pytest

from calculations.structural.beam_flexure import (
    PSI,
    analyze,
    design_area,
    design_depth,
    fy_for_compression_failure,
    lever_arm_iterations,
    limits,
)

IN = 25.4
IN2 = IN * IN
LB_IN = 4.4482216 * IN  # N·mm
FC = 3000 * PSI
FY = 60000 * PSI
B42 = 12 * IN
MU = (1.4 * 0.75 + 1.7 * 1.07) * 1e6 * LB_IN  # Ejemplo 4.2: U = 1.4D + 1.7L


@pytest.mark.parametrize(
    "fc, fy, rho_max, omega_max, a_max_d",
    [
        (3000, 40000, 0.0278, 0.371, 0.437),
        (3000, 60000, 0.0160, 0.322, 0.377),
        (4000, 40000, 0.0371, 0.371, 0.437),
        (4000, 60000, 0.0214, 0.321, 0.377),
        (5000, 40000, 0.0437, 0.350, 0.411),
        (5000, 60000, 0.0252, 0.302, 0.355),
    ],
)
def test_table_4_1(fc, fy, rho_max, omega_max, a_max_d):
    lim = limits(fc * PSI, fy * PSI)
    assert lim["rho_max"] == pytest.approx(rho_max, abs=1e-4)
    assert lim["omega_max"] == pytest.approx(omega_max, abs=1.5e-3)
    assert lim["a_max_d"] == pytest.approx(a_max_d, abs=1e-3)


@pytest.mark.parametrize("as_in2, failure, mu_lb_in", [(4.0, "tensión", 2.37e6), (8.0, "compresión", 3.49e6)])
def test_example_4_1(as_in2, failure, mu_lb_in):
    r = analyze(10 * IN, 18 * IN, as_in2 * IN2, FC, 40000 * PSI)
    assert r["failure"] == failure
    assert r["mn"] / LB_IN == pytest.approx(mu_lb_in, rel=5e-3)


def test_example_4_1_balanced():
    rho_b = limits(FC, 40000 * PSI)["rho_b"]
    assert rho_b == pytest.approx(0.0371, abs=1e-4)
    r = analyze(10 * IN, 18 * IN, rho_b * 180 * IN2, FC, 40000 * PSI)
    assert r["mn"] / LB_IN == pytest.approx(3.41e6, rel=5e-3)


def test_compression_failure_with_strong_steel():
    rho = limits(FC, 40000 * PSI)["rho_max"]
    assert fy_for_compression_failure(rho, FC) / PSI == pytest.approx(49600, rel=3e-3)


def test_example_4_2_required_moment():
    assert MU / LB_IN == pytest.approx(2.87e6, rel=1e-3)


def test_example_4_2_case_1_minimum_depth():
    lim = limits(FC, FY)
    assert lim["rho_max"] == pytest.approx(0.0160, abs=5e-5)
    assert lim["rho_min"] == pytest.approx(0.0033, abs=5e-5)
    r = design_depth(MU, B42, lim["rho_max"], FC, FY)
    assert r["d"] / IN == pytest.approx(18.5, abs=0.1)
    assert r["section"]["as"] / IN2 == pytest.approx(3.55, abs=0.02)


def test_example_4_2_case_2_known_depth():
    r = design_area(MU, B42, 27.4 * IN, FC, FY)
    assert r["fits"] and not r["min_governs"]
    assert r["section"]["rho"] == pytest.approx(0.00638, abs=2e-5)
    assert r["section"]["as"] / IN2 == pytest.approx(2.10, abs=0.01)


def test_example_4_2_case_3_trial_and_error():
    d = (30 - 2 - 0.5) * IN
    first = lever_arm_iterations(MU, B42, d, FC, FY, j0=0.87)[0]
    assert first["as"] / IN2 == pytest.approx(2.22, abs=0.01)
    assert first["a"] / d == pytest.approx(0.158, abs=1e-3)


def test_example_4_2_case_3_selected_bars():
    """2 barras #7 + 2 #6 = 2.08 plg². El libro cierra con d = 27.6 plg, no con las 27.5 supuestas."""
    r = analyze(B42, 27.6 * IN, 2.08 * IN2, FC, FY)
    assert r["a"] / (27.6 * IN) == pytest.approx(0.148, abs=1e-3)
    assert r["j"] == pytest.approx(0.926, abs=1e-3)
    assert r["phi_mn"] / LB_IN == pytest.approx(2.87e6, rel=2e-3)
    assert r["ok_min"] and r["ok_max"]


@pytest.mark.parametrize("a_d", [0.1, 0.35])
def test_example_4_2_rule_of_thumb(a_d):
    """p. 82: con estos materiales, 0.1 < a/d < 0.35 cumple siempre los límites de cuantía."""
    d = 27.5 * IN
    r = analyze(B42, d, a_d * d * 0.85 * FC * B42 / FY, FC, FY)
    assert r["ok_min"] and r["ok_max"]
