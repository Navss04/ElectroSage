"""FAISS vector store using BGE-small embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL, FAISS_INDEX_PATH
from src.ingestion.chunker import TextChunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class VectorStore:
    """Dense vector index backed by SentenceTransformer and FAISS IndexFlatIP."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self.index: faiss.Index | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def build(self, chunks: List[TextChunk], batch_size: int = 32) -> None:
        """Encode chunk texts and build normalized inner-product FAISS index."""
        texts = [f"{c.book_title} | {c.section}\n{c.text}" for c in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        vectors = np.asarray(embeddings, dtype=np.float32)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)

    def save(self, index_path: Path = FAISS_INDEX_PATH) -> None:
        if self.index is None:
            raise RuntimeError("FAISS index has not been built.")
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))

    def load(self, index_path: Path = FAISS_INDEX_PATH) -> None:
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        self.index = faiss.read_index(str(index_path))

    def search(self, query: str, top_k: int = 15) -> List[Tuple[int, float]]:
        """Return list of (chunk_idx, cosine_similarity) sorted descending."""
        if self.index is None:
            raise RuntimeError("FAISS index is not loaded.")
        q_emb = self.model.encode(
            [BGE_QUERY_PREFIX + query],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        q_vec = np.asarray(q_emb, dtype=np.float32)
        scores, indices = self.index.search(q_vec, top_k)
        results: List[Tuple[int, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if int(idx) >= 0:
                results.append((int(idx), float(score)))
        return results
