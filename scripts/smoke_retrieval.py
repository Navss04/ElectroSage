"""Smoke test for Vector-only vs Hybrid+Rerank retrieval across both Fiore textbooks."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.hybrid_retriever import HybridRetriever


def main() -> None:
    retriever = HybridRetriever()
    queries = [
        "What does Ohm's law state and how are voltage, current, and resistance related?",
        "State Kirchhoff's Voltage Law (KVL) for a series loop.",
        "Explain Thevenin's theorem for DC circuits.",
        "What is the barrier potential of a silicon PN junction diode?",
        "What is the relationship between collector current and base current in a BJT?",
        "What is the voltage gain of an inverting op-amp amplifier?",
    ]
    for q in queries:
        vec_hits = retriever.retrieve_vector_only(q, top_k=5)
        hyb_hits = retriever.retrieve_hybrid(q, candidate_k=15, top_k=5)
        print(f"\nQ: {q}", flush=True)
        print(
            "  VEC:",
            [(h.chunk.book_id, f"p.{h.chunk.pdf_page}", round(h.score, 3)) for h in vec_hits],
            flush=True,
        )
        print(
            "  HYB:",
            [
                (h.chunk.book_id, f"p.{h.chunk.pdf_page}", round(h.score, 3), h.chunk.section[:40])
                for h in hyb_hits
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
