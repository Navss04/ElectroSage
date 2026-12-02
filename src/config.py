"""Central configuration for ElectroSage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

PDF_DIR = BASE_DIR / "EDIO_SVCE_Challenge_Complete"
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "indexes"

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
BM25_INDEX_PATH = INDEX_DIR / "bm25.pkl"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"


@dataclass(frozen=True)
class BookSpec:
    book_id: str
    title: str
    filename: str

    @property
    def path(self) -> Path:
        return PDF_DIR / self.filename


BOOKS: tuple[BookSpec, ...] = (
    BookSpec(
        book_id="fiore_dc",
        title="Fiore – DC Electrical Circuit Analysis",
        filename="Fiore_DC_Electrical_Circuit_Analysis.pdf",
    ),
    BookSpec(
        book_id="fiore_semi",
        title="Fiore – Semiconductor Devices",
        filename="Fiore_Semiconductor_Devices.pdf",
    ),
)

# Chunking parameters
CHUNK_TARGET_WORDS = 350
CHUNK_MAX_WORDS = 450
CHUNK_OVERLAP_WORDS = 60
MIN_CHUNK_WORDS = 25

# Retrieval parameters
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CANDIDATE_K = 15
TOP_K = 5
RRF_K = 60

# Gemini parameters
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
