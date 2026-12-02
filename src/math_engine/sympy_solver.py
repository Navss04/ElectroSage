"""Safe SymPy-based numerical and symbolic solver with step-by-step output."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_SAFE_FUNCTIONS: Dict[str, Any] = {
    "sqrt": sp.sqrt,
    "log": sp.log,
    "ln": sp.log,
    "log10": lambda x: sp.log(x, 10),
    "exp": sp.exp,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "abs": sp.Abs,
    "pi": sp.pi,
    "E": sp.E,
}

_UNIT_MULTIPLIERS = {
    "G": "e9",
    "M": "e6",
    "k": "e3",
    "m": "e-3",
    "u": "e-6",
    "n": "e-9",
    "p": "e-12",
}

_UNIT_SUFFIX_RE = re.compile(r"(?<![A-Za-z_])(\d+(?:\.\d+)?)([GMkmunp])(?![A-Za-z0-9_])")


@dataclass
class CalculationResult:
    expression: str
    substitutions: Dict[str, float] = field(default_factory=dict)
    solve_for: Optional[str] = None
    symbolic_solution: str = ""
    numeric_value: Optional[float] = None
    unit: str = ""
    formula_source: str = ""
    steps: List[str] = field(default_factory=list)
    error: Optional[str] = None


def normalize_engineering_notation(text: str) -> str:
    """Convert engineering suffixes (e.g. 10k -> 10e3, 4.7m -> 4.7e-3) safely."""
    return _UNIT_SUFFIX_RE.sub(
        lambda m: f"{m.group(1)}{_UNIT_MULTIPLIERS[m.group(2)]}",
        text,
    )


def _safe_parse(expr_str: str, local_symbols: Dict[str, sp.Symbol]) -> sp.Expr:
    cleaned = normalize_engineering_notation(expr_str.strip())
    env: Dict[str, Any] = {**_SAFE_FUNCTIONS, **local_symbols}
    return parse_expr(cleaned, local_dict=env, transformations=_TRANSFORMATIONS, evaluate=True)


def solve_formula(
    expression: str,
    variables: Optional[Dict[str, float]] = None,
    solve_for: Optional[str] = None,
    unit: str = "",
    formula_source: str = "",
) -> CalculationResult:
    """Evaluate an expression or solve an equation using SymPy with step-by-step trace."""
    variables = variables or {}
    steps: List[str] = []

    try:
        # Collect symbol names from variables, solve_for, and identifiers in expression
        ident_names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression))
        ident_names.update(variables.keys())
        if solve_for:
            ident_names.add(solve_for)
        local_symbols = {
            name: sp.Symbol(name, real=True)
            for name in ident_names
            if name not in _SAFE_FUNCTIONS
        }

        if "=" in expression:
            lhs_str, rhs_str = expression.split("=", 1)
            lhs = _safe_parse(lhs_str, local_symbols)
            rhs = _safe_parse(rhs_str, local_symbols)
            equation = sp.Eq(lhs, rhs)
            steps.append(f"Equation: {sp.sstr(lhs)} = {sp.sstr(rhs)}")

            if not solve_for:
                # If LHS is a single symbol not in variables, solve for it
                if isinstance(lhs, sp.Symbol) and str(lhs) not in variables:
                    solve_for = str(lhs)
                else:
                    raise ValueError("Specify `solve_for` when passing an equation.")

            target_sym = local_symbols[solve_for]
            solutions = sp.solve(equation, target_sym)
            if not solutions:
                raise ValueError(f"No symbolic solution found for {solve_for}.")
            target_expr = solutions[0]
            steps.append(f"Symbolic solution: {solve_for} = {sp.sstr(target_expr)}")
        else:
            target_expr = _safe_parse(expression, local_symbols)
            steps.append(f"Expression: {sp.sstr(target_expr)}")

        sub_map = {
            local_symbols[k]: sp.Float(v)
            for k, v in variables.items()
            if k in local_symbols
        }
        if sub_map:
            sub_desc = ", ".join(f"{k} = {v}" for k, v in variables.items())
            steps.append(f"Substitute known values: {sub_desc}")

        evaluated = sp.N(target_expr.subs(sub_map))
        if not evaluated.is_number:
            unresolved = [str(s) for s in evaluated.free_symbols]
            raise ValueError(f"Missing values for symbol(s): {', '.join(unresolved)}")

        numeric_val = float(evaluated)
        unit_suffix = f" {unit}" if unit else ""
        steps.append(f"Result: {numeric_val:.6g}{unit_suffix}")

        return CalculationResult(
            expression=expression,
            substitutions=variables,
            solve_for=solve_for,
            symbolic_solution=sp.sstr(target_expr),
            numeric_value=numeric_val,
            unit=unit,
            formula_source=formula_source,
            steps=steps,
        )
    except Exception as exc:
        return CalculationResult(
            expression=expression,
            substitutions=variables,
            solve_for=solve_for,
            unit=unit,
            formula_source=formula_source,
            steps=steps,
            error=str(exc),
        )
