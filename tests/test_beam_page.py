"""Pruebas de la interfaz de diseño de vigas (sin navegador)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "structural" / "beam_singly_reinforced.py")


def _run(at):
    at.run(timeout=60)
    assert not at.exception, at.exception
    return at


def _metrics(at):
    return [float(m.value) for m in at.metric]


def _radio(at, label):
    return next(r for r in at.radio if r.label == label)


def _field(at, prefix):
    return next(n for n in at.number_input if n.label.startswith(prefix))


def test_changing_units_converts_instead_of_resetting():
    at = _run(AppTest.from_file(PAGE))
    _field(at, "Ancho").set_value(40.0)  # cm
    _run(at)
    as_cm2 = _metrics(at)[0]
    at.selectbox[0].set_value(at.selectbox[0].options[1])  # SI
    _run(at)
    assert _field(at, "Ancho").value == pytest.approx(400.0)
    assert _metrics(at)[0] == pytest.approx(as_cm2 * 100, rel=1e-3)
    at.selectbox[0].set_value(at.selectbox[0].options[0])
    _run(at)
    assert _field(at, "Ancho").value == pytest.approx(40.0)


@pytest.mark.parametrize("unit_index", range(4))
@pytest.mark.parametrize("mode_index", range(3))
def test_step_by_step_runs_in_every_unit_and_mode(unit_index, mode_index):
    at = _run(AppTest.from_file(PAGE))
    at.selectbox[0].set_value(at.selectbox[0].options[unit_index])
    _radio(at, "Nivel de detalle").set_value("Paso a paso")
    _radio(at, "Qué quieres hacer").set_value(_radio(at, "Qué quieres hacer").options[mode_index])
    _run(at)
    assert len(at.metric) == 4 and at.latex


def test_summary_hides_extras():
    at = _run(AppTest.from_file(PAGE))
    _radio(at, "Nivel de detalle").set_value("Resumen")
    _run(at)
    assert not at.latex
    assert [s.value for s in at.subheader] == ["1. Datos", "2. Resultado"]


def test_book_example_button():
    at = _run(AppTest.from_file(PAGE))
    at.selectbox[0].set_value(at.selectbox[0].options[3])
    _run(at)
    at.button[0].click()
    _run(at)
    _radio(at, "Peralte").set_value("Ingresar d")
    _run(at)
    assert _metrics(at)[:2] == [pytest.approx(2.10, abs=0.01), pytest.approx(27.4)]
