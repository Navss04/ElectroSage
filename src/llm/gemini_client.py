"""Gemini grounded QA client with SymPy tool integration."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List

from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.llm.prompts import ABSTENTION_TEXT, SYSTEM_INSTRUCTION, build_qa_prompt
from src.math_engine.sympy_solver import CalculationResult, solve_formula
from src.retrieval.hybrid_retriever import RetrievedChunk


@dataclass
class QAResponse:
    answer: str
    sources: List[RetrievedChunk] = field(default_factory=list)
    calculations: List[CalculationResult] = field(default_factory=list)
    abstained: bool = False


class GeminiQAClient:
    """Grounded QA client backed by Gemini and SymPy."""

    def __init__(self, api_key: str | None = None, model: str = GEMINI_MODEL) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or GEMINI_API_KEY
        if not resolved_key or resolved_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to .env or set the environment variable."
            )
        self.client = genai.Client(api_key=resolved_key)
        self.model = model

    def answer(self, question: str, retrieved: List[RetrievedChunk]) -> QAResponse:
        """Generate a grounded answer from top retrieved chunks, calling SymPy for math."""
        if not retrieved:
            return QAResponse(
                answer=ABSTENTION_TEXT,
                sources=[],
                calculations=[],
                abstained=True,
            )

        calculations: List[CalculationResult] = []

        def run_sympy_solver(
            expression: str,
            variables_json: str = "{}",
            solve_for: str = "",
            unit: str = "",
            formula_source: str = "",
        ) -> str:
            """Solve or evaluate an electronics formula numerically using SymPy.

            Args:
                expression: Equation (e.g. 'V = I * R') or expression (e.g. 'Vin * R2 / (R1 + R2)').
                variables_json: JSON object mapping variable names to numeric values, e.g. '{"V": 12, "R": 2000}'.
                solve_for: Target variable name when expression is an equation.
                unit: Physical unit for the final result (e.g. 'A', 'V', 'mA', 'ohm').
                formula_source: Citation string for the formula, e.g. 'Fiore – DC Electrical Circuit Analysis, PDF p. 32'.
            """
            try:
                variables = json.loads(variables_json) if variables_json else {}
                clean_vars = {str(k): float(v) for k, v in variables.items()}
            except Exception as exc:
                return json.dumps({"error": f"Invalid variables_json: {exc}"})

            res = solve_formula(
                expression=expression,
                variables=clean_vars,
                solve_for=solve_for or None,
                unit=unit,
                formula_source=formula_source,
            )
            calculations.append(res)
            return json.dumps(
                {
                    "symbolic_solution": res.symbolic_solution,
                    "numeric_value": res.numeric_value,
                    "unit": res.unit,
                    "formula_source": res.formula_source,
                    "steps": res.steps,
                    "error": res.error,
                }
            )

        prompt = build_qa_prompt(question, retrieved)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[run_sympy_solver],
            temperature=0.1,
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

        answer_text = (response.text or "").strip() or ABSTENTION_TEXT
        abstained = ABSTENTION_TEXT.lower() in answer_text.lower() or (
            "cannot answer this from the provided textbooks" in answer_text.lower()
        )
        return QAResponse(
            answer=answer_text,
            sources=retrieved,
            calculations=calculations,
            abstained=abstained,
        )
