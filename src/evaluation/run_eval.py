"""Evaluate Vector-only vs. Hybrid (+ Rerank) retrieval on Top-5 hit rate."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import EVAL_RESULTS_PATH
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk

DEFAULT_EVAL_PATH = Path(__file__).resolve().parent / "eval_dataset.json"


def _is_hit(results: List[RetrievedChunk], expected_book_id: str, expected_pages: List[int]) -> bool:
    expected_set = set(expected_pages)
    for item in results:
        if item.chunk.book_id == expected_book_id and item.chunk.pdf_page in expected_set:
            return True
    return False


def run_evaluation(
    eval_path: Path = DEFAULT_EVAL_PATH,
    output_path: Path = EVAL_RESULTS_PATH,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Run vector-only vs hybrid+rerank evaluation and save JSON report."""
    with eval_path.open("r", encoding="utf-8") as f:
        dataset: List[Dict[str, Any]] = json.load(f)

    retriever = HybridRetriever()
    details: List[Dict[str, Any]] = []
    vector_hits = 0
    hybrid_hits = 0

    for item in dataset:
        q = item["question"]
        book_id = item["expected_book_id"]
        expected_pages = item["expected_pdf_pages"]

        vec_res = retriever.retrieve_vector_only(q, top_k=top_k)
        hyb_res = retriever.retrieve_hybrid(q, top_k=top_k)

        vec_hit = _is_hit(vec_res, book_id, expected_pages)
        hyb_hit = _is_hit(hyb_res, book_id, expected_pages)

        vector_hits += int(vec_hit)
        hybrid_hits += int(hyb_hit)

        details.append(
            {
                "id": item["id"],
                "question": q,
                "expected_book_id": book_id,
                "expected_pdf_pages": expected_pages,
                "vector_hit": vec_hit,
                "hybrid_hit": hyb_hit,
                "vector_top_pages": [f"{r.chunk.book_id}:p{r.chunk.pdf_page}" for r in vec_res],
                "hybrid_top_pages": [f"{r.chunk.book_id}:p{r.chunk.pdf_page}" for r in hyb_res],
            }
        )

    total = len(dataset)
    report: Dict[str, Any] = {
        "total_questions": total,
        "top_k": top_k,
        "vector_only_hits": vector_hits,
        "vector_only_hit_rate": round(vector_hits / total, 4) if total else 0.0,
        "hybrid_rerank_hits": hybrid_hits,
        "hybrid_rerank_hit_rate": round(hybrid_hits / total, 4) if total else 0.0,
        "details": details,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> None:
    report = run_evaluation()
    print(f"Evaluated {report['total_questions']} questions (Top-{report['top_k']} Hit Rate):")
    print(
        f"  Vector-only:     {report['vector_only_hits']}/{report['total_questions']} "
        f"({report['vector_only_hit_rate'] * 100:.1f}%)"
    )
    print(
        f"  Hybrid + Rerank: {report['hybrid_rerank_hits']}/{report['total_questions']} "
        f"({report['hybrid_rerank_hit_rate'] * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
