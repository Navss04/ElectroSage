"""Tests for prompt formatting and abstention handling."""

from src.ingestion.chunker import TextChunk
from src.llm.prompts import ABSTENTION_TEXT, build_qa_prompt
from src.retrieval.hybrid_retriever import RetrievedChunk


def test_build_qa_prompt_includes_exact_book_and_page():
    chunk = TextChunk(
        chunk_id="fiore_dc_p032_c01",
        book_id="fiore_dc",
        book_title="Fiore – DC Electrical Circuit Analysis",
        pdf_page=32,
        section="2.2 Ohm's Law",
        text="Current is directly proportional to voltage and inversely proportional to resistance.",
        word_count=11,
    )
    prompt = build_qa_prompt(
        "What does Ohm's law state?",
        [RetrievedChunk(chunk=chunk, score=0.95, retrieval_method="hybrid_rerank")],
    )
    assert "Fiore – DC Electrical Circuit Analysis" in prompt
    assert "PDF p. 32" in prompt
    assert "2.2 Ohm's Law" in prompt
    assert ABSTENTION_TEXT
