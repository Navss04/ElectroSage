"""PyMuPDF-based PDF extraction preserving exact 1-based PDF page numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import pymupdf

from src.config import BookSpec

_SECTION_RE = re.compile(
    r"^(?:Chapter\s+\d+(?:\s*[:\-]\s*.+)?|Appendix\s+[A-Z](?:\s*[:\-]\s*.+)?|\d+\.\d+(?:\.\d+)?\s+[A-Z][^\n]{2,80})$"
)


@dataclass
class PageRecord:
    book_id: str
    book_title: str
    pdf_page: int  # 1-based PDF page number
    section: str
    text: str


def _clean_page_text(raw_text: str) -> str:
    """Normalize line breaks and whitespace while preserving paragraph structure."""
    # Rejoin hyphenated words split across lines
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", raw_text)
    # Normalize CRLF and excessive blank lines
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned_lines: List[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                cleaned_lines.append("")
        else:
            blank_streak = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _detect_section(text: str, current_section: str) -> str:
    """Detect the latest section or chapter heading on the page."""
    detected = current_section
    for line in text.split("\n"):
        candidate = line.strip()
        if not candidate or len(candidate) > 90:
            continue
        if _SECTION_RE.match(candidate):
            detected = candidate
    return detected


def extract_book_pages(book: BookSpec) -> List[PageRecord]:
    """Extract all pages from a textbook PDF with exact 1-based pdf_page numbers."""
    if not book.path.exists():
        raise FileNotFoundError(f"PDF not found: {book.path}")

    records: List[PageRecord] = []
    current_section = "Front Matter"

    with pymupdf.open(book.path) as doc:
        for page_index in range(len(doc)):
            pdf_page = page_index + 1  # Exact 1-based PDF page number
            raw_text = doc[page_index].get_text("text") or ""
            cleaned = _clean_page_text(raw_text)
            if not cleaned:
                continue
            current_section = _detect_section(cleaned, current_section)
            records.append(
                PageRecord(
                    book_id=book.book_id,
                    book_title=book.title,
                    pdf_page=pdf_page,
                    section=current_section,
                    text=cleaned,
                )
            )
    return records
