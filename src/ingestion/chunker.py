"""Page-grounded text chunking and JSONL persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List

from src.config import (
    CHUNK_MAX_WORDS,
    CHUNK_OVERLAP_WORDS,
    CHUNK_TARGET_WORDS,
    MIN_CHUNK_WORDS,
)
from src.ingestion.pdf_extractor import PageRecord


@dataclass
class TextChunk:
    chunk_id: str
    book_id: str
    book_title: str
    pdf_page: int  # Exact 1-based PDF page number
    section: str
    text: str
    word_count: int


def _split_words_with_overlap(
    words: List[str],
    target_words: int = CHUNK_TARGET_WORDS,
    max_words: int = CHUNK_MAX_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> List[List[str]]:
    """Split a word list into overlapping windows without exceeding max_words."""
    if len(words) <= max_words:
        return [words]

    windows: List[List[str]] = []
    step = max(1, target_words - overlap_words)
    start = 0
    while start < len(words):
        end = min(len(words), start + target_words)
        windows.append(words[start:end])
        if end >= len(words):
            break
        start += step
    return windows


def chunk_pages(
    pages: Iterable[PageRecord],
    target_words: int = CHUNK_TARGET_WORDS,
    max_words: int = CHUNK_MAX_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
    min_words: int = MIN_CHUNK_WORDS,
) -> List[TextChunk]:
    """Chunk extracted pages while keeping every chunk strictly on a single pdf_page."""
    chunks: List[TextChunk] = []
    for page in pages:
        words = page.text.split()
        if len(words) < min_words:
            continue

        windows = _split_words_with_overlap(
            words,
            target_words=target_words,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        for idx, win in enumerate(windows, start=1):
            if len(win) < min_words and len(windows) > 1 and idx == len(windows):
                # Merge tiny trailing tail into previous chunk if within max_words
                if len(chunks[-1].text.split()) + len(win) <= max_words + overlap_words:
                    merged_text = chunks[-1].text + " " + " ".join(win)
                    chunks[-1] = TextChunk(
                        chunk_id=chunks[-1].chunk_id,
                        book_id=chunks[-1].book_id,
                        book_title=chunks[-1].book_title,
                        pdf_page=chunks[-1].pdf_page,
                        section=chunks[-1].section,
                        text=merged_text,
                        word_count=len(merged_text.split()),
                    )
                    continue

            chunk_text = " ".join(win)
            chunks.append(
                TextChunk(
                    chunk_id=f"{page.book_id}_p{page.pdf_page:03d}_c{idx:02d}",
                    book_id=page.book_id,
                    book_title=page.book_title,
                    pdf_page=page.pdf_page,
                    section=page.section,
                    text=chunk_text,
                    word_count=len(win),
                )
            )
    return chunks


def save_chunks_jsonl(chunks: Iterable[TextChunk], output_path: Path) -> int:
    """Save chunks to a JSONL file and return the number of written chunks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_chunks_jsonl(input_path: Path) -> List[TextChunk]:
    """Load chunks from a JSONL file."""
    chunks: List[TextChunk] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            chunks.append(TextChunk(**data))
    return chunks
