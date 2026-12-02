"""BM25 keyword retrieval index."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import BM25_INDEX_PATH
from src.ingestion.chunker import TextChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    """Tokenize electronics text while preserving numbers, decimals, and hyphenated terms."""
    return _TOKEN_RE.findall(text.lower())


class BM25Store:
    """BM25Okapi index over textbook chunks."""

    def __init__(self) -> None:
        self.bm25: BM25Okapi | None = None

    def build(self, chunks: List[TextChunk]) -> None:
        corpus = [tokenize(f"{c.book_title} {c.section} {c.text}") for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def save(self, index_path: Path = BM25_INDEX_PATH) -> None:
        if self.bm25 is None:
            raise RuntimeError("BM25 index has not been built.")
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("wb") as f:
            pickle.dump(self.bm25, f)

    def load(self, index_path: Path = BM25_INDEX_PATH) -> None:
        if not index_path.exists():
            raise FileNotFoundError(f"BM25 index not found: {index_path}")
        with index_path.open("rb") as f:
            self.bm25 = pickle.load(f)

    def search(self, query: str, top_k: int = 15) -> List[Tuple[int, float]]:
        """Return list of (chunk_idx, bm25_score) sorted descending."""
        if self.bm25 is None:
            raise RuntimeError("BM25 index is not loaded.")
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0.0]
