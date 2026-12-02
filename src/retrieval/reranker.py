"""Cross-Encoder reranker for retrieved candidate chunks."""

from __future__ import annotations

from typing import List, Tuple

from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL
from src.ingestion.chunker import TextChunk


class CrossEncoderReranker:
    """Reranks candidate chunks using a lightweight Cross-Encoder."""

    def __init__(self, model_name: str = RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[TextChunk],
        top_k: int = 5,
    ) -> List[Tuple[TextChunk, float]]:
        """Score (query, chunk) pairs and return top_k sorted descending."""
        if not candidates:
            return []
        pairs = [(query, f"{c.book_title} | {c.section}\n{c.text}") for c in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = sorted(
            zip(candidates, [float(s) for s in scores]),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:top_k]
