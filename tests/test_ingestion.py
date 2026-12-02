"""Tests for PDF extraction and chunking."""

from src.config import BOOKS
from src.ingestion.chunker import chunk_pages
from src.ingestion.pdf_extractor import PageRecord, extract_book_pages


def test_chunk_pages_preserves_exact_1_based_page():
    pages = [
        PageRecord(
            book_id="fiore_dc",
            book_title="Fiore – DC Electrical Circuit Analysis",
            pdf_page=10,
            section="1.1 Introduction",
            text=" ".join(["resistor"] * 50),
        )
    ]
    chunks = chunk_pages(pages)
    assert len(chunks) == 1
    assert chunks[0].pdf_page == 10
    assert chunks[0].book_title == "Fiore – DC Electrical Circuit Analysis"
    assert chunks[0].section == "1.1 Introduction"


def test_extract_both_books_preserves_page_bounds():
    dc_book, semi_book = BOOKS
    dc_pages = extract_book_pages(dc_book)
    semi_pages = extract_book_pages(semi_book)

    assert len(dc_pages) > 300
    assert len(semi_pages) > 400
    assert all(p.pdf_page >= 1 for p in dc_pages)
    assert all(p.pdf_page >= 1 for p in semi_pages)
    assert max(p.pdf_page for p in dc_pages) <= 374
    assert max(p.pdf_page for p in semi_pages) <= 485
