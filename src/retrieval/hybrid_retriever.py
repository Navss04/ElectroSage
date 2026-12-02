"""Hybrid retriever wrapping the ChatPDF RAG core (FAISS + BM25 + RRF + Cross-Encoder)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from src.config import BOOKS, CANDIDATE_K, TOP_K
from src.ingestion.chunker import TextChunk
from src.retrieval import chatpdf_rag as rag

STORE_NAME = "electrosage"
_TITLE_TO_ID: Dict[str, str] = {b.title: b.book_id for b in BOOKS}


@dataclass
class RetrievedChunk:
    chunk: TextChunk
    score: float
    retrieval_method: str


class HybridRetriever:
    """Unified retriever supporting vector-only baseline and hybrid + rerank."""

    def __init__(self, store_name: str = STORE_NAME) -> None:
        self.store = rag.load_store(store_name)
        self.model = rag.load_embedding_model()
        self.reranker = rag.load_reranker()

    def _to_retrieved(self, hit: dict, method: str) -> RetrievedChunk:
        title = hit["doc"]
        page = int(hit["page"] or 1)
        idx = int(hit["idx"])
        book_id = _TITLE_TO_ID.get(title, title)
        chunk = TextChunk(
            chunk_id=f"{book_id}_p{page:03d}_i{idx:04d}",
            book_id=book_id,
            book_title=title,
            pdf_page=page,
            section=hit.get("section", "") or "General",
            text=hit["text"],
            word_count=len(hit["text"].split()),
        )
        return RetrievedChunk(chunk=chunk, score=float(hit["score"]), retrieval_method=method)

    def retrieve_vector_only(self, query: str, top_k: int = TOP_K) -> List[RetrievedChunk]:
        """Baseline dense vector retrieval (FAISS only, no BM25, no reranker)."""
        hits = rag.search(
            self.store,
            self.model,
            query,
            k=top_k,
            hybrid=False,
            reranker=None,
        )
        return [self._to_retrieved(h, "vector_only") for h in hits]

    def retrieve_hybrid(
        self,
        query: str,
        candidate_k: int = CANDIDATE_K,
        top_k: int = TOP_K,
    ) -> List[RetrievedChunk]:
        """Hybrid RRF fusion (top candidate_k=15) followed by Cross-Encoder reranking (top_k=5)."""
        hits = rag.search(
            self.store,
            self.model,
            query,
            k=top_k,
            hybrid=True,
            candidate_k=candidate_k,
            reranker=self.reranker,
        )
        return [self._to_retrieved(h, "hybrid_rerank") for h in hits]
