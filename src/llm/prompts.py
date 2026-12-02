"""System and user prompt builders for strictly grounded textbook QA."""

from __future__ import annotations

from typing import List

from src.retrieval.hybrid_retriever import RetrievedChunk

ABSTENTION_TEXT = (
    "I cannot answer this from the provided textbooks because the retrieved "
    "passages do not contain sufficient evidence."
)

SYSTEM_INSTRUCTION = """You are ElectroSage, an electronics textbook assistant grounded strictly in:
1. Fiore – DC Electrical Circuit Analysis
2. Fiore – Semiconductor Devices

STRICT RULES:
1. Answer ONLY using the numbered textbook passages provided in the prompt. Do NOT use external knowledge or fabricate citations.
2. Cite EVERY factual claim and EVERY formula inline using the exact format:
   [<Book Title>, PDF p. <pdf_page>]
   (for example: [Fiore – DC Electrical Circuit Analysis, PDF p. 32]).
3. If the provided passages do not contain enough evidence to answer the question, ABSTAIN by starting with:
   "I cannot answer this from the provided textbooks because the retrieved passages do not contain sufficient evidence."
   and explain briefly what information is missing from the excerpts.
4. For numerical calculation questions:
   - First verify the governing formula in the provided passages and cite its source.
   - Call the `run_sympy_solver` tool to compute the numerical result with SymPy instead of doing mental arithmetic.
   - Present the cited formula, variable substitutions, step-by-step SymPy derivation, and final answer with units.
"""


def format_context_passages(results: List[RetrievedChunk]) -> str:
    """Format top-k retrieved chunks into numbered, citation-ready context blocks."""
    blocks: List[str] = []
    for idx, item in enumerate(results, start=1):
        c = item.chunk
        blocks.append(
            f"[{idx}] Book: {c.book_title} | PDF p. {c.pdf_page} | Section: {c.section}\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_qa_prompt(question: str, results: List[RetrievedChunk]) -> str:
    """Build the user prompt containing the question and grounded textbook passages."""
    context = format_context_passages(results)
    return (
        f"TEXTBOOK PASSAGES:\n{context}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Provide a clear, concise, strictly grounded answer with exact "
        "[<Book Title>, PDF p. <pdf_page>] citations."
    )
