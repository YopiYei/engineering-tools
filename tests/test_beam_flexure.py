"""Etapa 1: pruebas de teoría (Park y Paulay, §4.1). No usan resultados numéricos de los ejemplos.

Los ejemplos y tablas publicados se comprueban aparte, en test_beam_flexure_examples.py.
"""

import pytest

from calculations.structural.beam_flexure import (
    EPS_CU,
    ES_DEFAULT,
    analyze,
    design_area,
    design_depth,
    fy_for_compression_failure,
    limits,
)

B, D, FC, FY = 300.0, 540.0, 21.0, 420.0  # mm, mm, MPa, MPa
RHO_B = limits(FC, FY)["rho_b"]


@pytest.mark.parametrize("fraction", [0.2, 0.75, 1.0, 1.4, 2.0])
def test_equilibrium_and_strain_compatibility(fraction):
    as_ = fraction * RHO_B * B * D
    r = analyze(B, D, as_, FC, FY)
    assert 0.85 * FC * r["a"] * B == pytest.approx(as_ * r["fs"])  # C = T
    assert r["a"] == pytest.approx(r["beta1"] * r["c"])
    assert r["eps_s"] == pytest.approx(EPS_CU * (D - r["c"]) / r["c"])  # Ec. 4.7
    assert r["fs"] == pytest.approx(min(FY, ES_DEFAULT * r["eps_s"]))
    assert r["mn"] == pytest.approx(as_ * r["fs"] * (D - r["a"] / 2))  # Ec. 4.4


def test_balanced_section():
    r = analyze(B, D, RHO_B * B * D, FC, FY)
    assert r["eps_s"] == pytest.approx(FY / ES_DEFAULT)
    assert r["failure"] == "balanceada"


def test_failure_type_and_continuity_at_balance():
    below, above = (analyze(B, D, f * RHO_B * B * D, FC, FY) for f in (0.999999, 1.000001))
    assert below["mn"] == pytest.approx(above["mn"], rel=1e-5)
    assert analyze(B, D, 0.5 * RHO_B * B * D, FC, FY)["failure"] == "tensión"
    assert analyze(B, D, 1.5 * RHO_B * B * D, FC, FY)["failure"] == "compresión"


def test_maximum_ratio():
    lim = limits(FC, FY)
    assert lim["rho_max"] == pytest.approx(0.75 * lim["rho_b"])  # Ec. 4.18
    assert lim["a_max_d"] == pytest.approx(0.75 * lim["ab_d"])  # Ec. 4.21
    fy_limit = fy_for_compression_failure(lim["rho_max"], FC)
    assert limits(FC, fy_limit)["rho_b"] == pytest.approx(lim["rho_max"])


def test_design_inverts_analysis_with_smaller_root():
    r = design_area(2.0e8, B, D, FC, FY)
    assert r["section"]["phi_mn"] == pytest.approx(2.0e8)
    assert r["section"]["rho"] < r["rho_max"]  # raíz menor (Fig. 4.7)
    deep = design_depth(2.0e8, B, r["section"]["rho"], FC, FY)
    assert deep["d"] == pytest.approx(D)


def test_section_too_small_and_minimum_steel():
    assert not design_area(9.0e8, B, D, FC, FY)["fits"]
    r = design_area(1.0e7, B, D, FC, FY)
    assert r["min_governs"] and r["section"]["rho"] == pytest.approx(r["rho_min"])


def test_invalid_input():
    with pytest.raises(ValueError):
        analyze(0, 500, 1000, 21, 420)
