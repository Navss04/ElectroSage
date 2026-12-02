"""Build script: extracts both PDFs with ChatPDF's PyMuPDF pipeline and builds FAISS + BM25."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BOOKS
from src.retrieval import chatpdf_rag as rag

STORE_NAME = "electrosage"


def main() -> None:
    store = rag.RAGStore()
    for book in BOOKS:
        print(f"Extracting {book.title} ({book.filename})...", flush=True)
        data = book.path.read_bytes()
        blocks, info = rag.extract_pdf(data)
        chunks, metas = rag.chunk_blocks(blocks)
        print(f"  Pages: {info['pages']}, Chunks: {len(chunks)}", flush=True)
        store.add_document(
            book.title,
            chunks,
            {"book_id": book.book_id, "sha1": rag.file_hash(data), **info},
            metas,
        )

    print(f"Loading embedding model ({rag.EMBEDDING_MODEL_NAME}) and building FAISS + BM25...", flush=True)
    model = rag.load_embedding_model()
    embedded = rag.build_indexes(store, model)
    folder = rag.save_store(store, STORE_NAME)
    print(f"Embedded {embedded} chunks. Saved store to {folder}.", flush=True)


if __name__ == "__main__":
    main()
