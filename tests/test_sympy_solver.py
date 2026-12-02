"""Tests for SymPy numerical solver."""

import pytest

from src.math_engine.sympy_solver import normalize_engineering_notation, solve_formula


def test_normalize_engineering_notation():
    assert normalize_engineering_notation("10k + 4.7m") == "10e3 + 4.7e-3"


def test_solve_ohms_law_equation():
    res = solve_formula(
        expression="V = I * R",
        variables={"V": 12.0, "R": 2000.0},
        solve_for="I",
        unit="A",
        formula_source="Fiore – DC Electrical Circuit Analysis, PDF p. 32",
    )
    assert res.error is None
    assert res.numeric_value == pytest.approx(0.006)
    assert len(res.steps) >= 3


def test_evaluate_voltage_divider():
    res = solve_formula(
        expression="Vin * R2 / (R1 + R2)",
        variables={"Vin": 15.0, "R1": 10000.0, "R2": 5000.0},
        unit="V",
    )
    assert res.error is None
    assert res.numeric_value == pytest.approx(5.0)
