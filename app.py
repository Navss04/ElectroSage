"""ElectroSage – Electronics Book Assistant Streamlit UI."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import GEMINI_MODEL, INDEX_DIR
from src.llm.gemini_client import GeminiQAClient
from src.math_engine.sympy_solver import solve_formula
from src.retrieval.hybrid_retriever import STORE_NAME, HybridRetriever

st.set_page_config(
    page_title="ElectroSage – Electronics Book Assistant",
    layout="wide",
)

_CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .es-hero-note {
        border-left: 3px solid #2563eb;
        background-color: rgba(37, 99, 235, 0.06);
        padding: 0.85rem 1rem;
        border-radius: 0.35rem;
        margin-bottom: 1rem;
        font-size: 0.95rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(37, 99, 235, 0.2);
        border-radius: 0.5rem;
        padding: 0.75rem 1rem;
    }
</style>
"""


@st.cache_resource(show_spinner="Loading FAISS, BM25, and Cross-Encoder models...")
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


def _resolve_gemini_api_key() -> str | None:
    """Resolve Gemini API key from environment variables or deployment secrets."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "your_gemini_api_key_here":
        return env_key
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass
    return None


def _deduplicate_sources(retrieved: List[Any]) -> List[Dict[str, Any]]:
    """Convert retrieved chunks to display dicts while deduplicating identical (book, page) pairs."""
    seen_pages = set()
    sources: List[Dict[str, Any]] = []
    for r in retrieved:
        key = (r.chunk.book_title, r.chunk.pdf_page)
        if key in seen_pages:
            continue
        seen_pages.add(key)
        sources.append(
            {
                "book_title": r.chunk.book_title,
                "pdf_page": r.chunk.pdf_page,
                "section": r.chunk.section,
                "score": r.score,
                "text": r.chunk.text,
            }
        )
    return sources


def _render_qa_extras(
    sources_payload: List[Dict[str, Any]],
    calcs_payload: List[Dict[str, Any]],
) -> None:
    """Render SymPy calculation steps and cited textbook passages."""
    if calcs_payload:
        with st.expander("SymPy Calculation Steps", expanded=True):
            for calc in calcs_payload:
                for step in calc["steps"]:
                    st.markdown(f"- {step}")
                if calc.get("formula_source"):
                    st.caption(f"Formula source: {calc['formula_source']}")

    if sources_payload:
        with st.expander(f"Cited Textbook Passages ({len(sources_payload)})"):
            for i, src in enumerate(sources_payload, start=1):
                st.markdown(
                    f"**[{i}] {src['book_title']} — PDF p. {src['pdf_page']}** "
                    f"(`{src['section']}`, score: `{src['score']:.4f}`)"
                )
                snippet = src["text"][:600] + ("..." if len(src["text"]) > 600 else "")
                st.markdown(f"> {snippet}")


_MATH_FUNCS = {"sqrt", "log", "ln", "log10", "exp", "sin", "cos", "tan", "abs", "pi", "e"}


def _lookup_formula_citation(
    retriever: HybridRetriever,
    expression: str,
    solve_for: str = "",
) -> Optional[Dict[str, Any]]:
    """Search indexed textbooks for a passage supporting the given formula.

    Returns the top supporting passage only when both score and symbol-overlap
    thresholds are met; returns None if evidence is insufficient.
    """
    query = f"{expression} {solve_for}".strip()
    if not query:
        return None

    identifiers = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]*", expression)
        if tok.lower() not in _MATH_FUNCS
    ]
    unique_idents = list(dict.fromkeys(identifiers))
    min_matches = 2 if len(unique_idents) >= 2 else len(unique_idents)

    hits = retriever.retrieve_hybrid(query, top_k=5)
    for hit in hits:
        if hit.score < 0.55:
            continue
        text_lower = hit.chunk.text.lower()
        matched = sum(1 for ident in unique_idents if ident in text_lower)
        if matched >= min_matches:
            return {
                "book_title": hit.chunk.book_title,
                "pdf_page": hit.chunk.pdf_page,
                "section": hit.chunk.section,
                "score": hit.score,
                "text": hit.chunk.text,
            }
    return None


def main() -> None:
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    st.title("ElectroSage – Electronics Book Assistant")

    with st.sidebar:
        st.header("Example Questions")
        examples = [
            "What does Ohm's law state and what are its units?",
            "State Kirchhoff's Voltage Law (KVL) and how it applies to a series loop.",
            "Calculate the current when 20 V is applied across a 10 Ω resistor.",
            "What is the barrier potential of a silicon PN junction diode at room temperature?",
            "Explain quantum computing.",
        ]
        for ex in examples:
            if st.button(ex, width="stretch"):
                st.session_state["prefill_question"] = ex

    indexes_ready = (INDEX_DIR / STORE_NAME / "faiss.index").exists()
    if not indexes_ready:
        st.warning(
            "Indexes not found. Run `python scripts/build_index.py` first to extract PDFs and build FAISS/BM25."
        )
        return

    retriever = get_retriever()

    tab_chat, tab_calc = st.tabs(["Textbook Q&A", "SymPy Calculator"])

    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state["messages"] = []

        if not st.session_state["messages"]:
            st.markdown(
                '<div class="es-hero-note">'
                "<strong>Welcome to ElectroSage.</strong> Ask conceptual or numerical questions "
                "from <em>Fiore – DC Electrical Circuit Analysis</em> and "
                "<em>Fiore – Semiconductor Devices</em>. Answers include exact PDF page citations "
                "and SymPy-verified calculation steps, or abstain when evidence is not in the textbooks."
                "</div>",
                unsafe_allow_html=True,
            )

        for msg in st.session_state["messages"]:
            avatar = ":material/person:" if msg["role"] == "user" else ":material/menu_book:"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                _render_qa_extras(msg.get("sources", []), msg.get("calculations", []))

        default_q = st.session_state.pop("prefill_question", "")
        user_q = st.chat_input("Ask a question about DC circuits or semiconductor devices...")
        query = user_q or default_q

        if query:
            st.session_state["messages"].append({"role": "user", "content": query})
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(query)

            with st.chat_message("assistant", avatar=":material/menu_book:"):
                with st.spinner("Searching textbooks and verifying calculations..."):
                    retrieved = retriever.retrieve_hybrid(query)
                    sources_payload = _deduplicate_sources(retrieved)
                    calcs_payload: List[Dict[str, Any]] = []
                    error_msg: str | None = None

                    try:
                        api_key = _resolve_gemini_api_key()
                        qa_client = GeminiQAClient(api_key=api_key, model=GEMINI_MODEL)
                        qa_resp = qa_client.answer(query, retrieved)
                        answer_text = qa_resp.answer
                        calcs_payload = [
                            {
                                "steps": c.steps,
                                "formula_source": c.formula_source,
                                "numeric_value": c.numeric_value,
                                "unit": c.unit,
                            }
                            for c in qa_resp.calculations
                        ]
                    except Exception as exc:
                        error_msg = (
                            f"Gemini is currently unavailable ({exc}). "
                            "Verify `GEMINI_API_KEY` in `.env` or deployment secrets and retry."
                        )
                        answer_text = error_msg

                if error_msg:
                    st.error(error_msg)
                else:
                    st.markdown(answer_text)

                _render_qa_extras(sources_payload, calcs_payload)

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sources": sources_payload,
                        "calculations": calcs_payload,
                    }
                )

    with tab_calc:
        st.subheader("Standalone SymPy Electronics Calculator")
        st.caption("Evaluate textbook formulas symbolically and numerically with step-by-step output.")
        expr_input = st.text_input("Formula or Equation", value="V = I * R")
        vars_input = st.text_input("Known Variables (JSON)", value='{"V": 12, "R": 2000}')
        col1, col2, col3 = st.columns(3)
        solve_for_input = col1.text_input("Solve For (if equation)", value="I")
        unit_input = col2.text_input("Output Unit", value="A")
        source_input = col3.text_input(
            "Formula Source Citation",
            value="Fiore – DC Electrical Circuit Analysis, PDF p. 79",
        )
        auto_lookup = st.checkbox(
            "Auto-lookup supporting textbook passage",
            value=False,
            help="Search both indexed Fiore textbooks for a passage supporting this formula.",
        )
        if st.button("Compute with SymPy", type="primary"):
            try:
                parsed_vars = {str(k): float(v) for k, v in json.loads(vars_input).items()}
                res = solve_formula(
                    expression=expr_input,
                    variables=parsed_vars,
                    solve_for=solve_for_input or None,
                    unit=unit_input,
                    formula_source=source_input.strip(),
                )
                if res.error:
                    st.error(res.error)
                else:
                    for step in res.steps:
                        st.markdown(f"- {step}")
                    if res.formula_source:
                        st.markdown(f"**Source:** {res.formula_source}")
                    else:
                        st.info("No source citation was provided.")

                    if auto_lookup:
                        with st.spinner("Searching textbooks for supporting formula passage..."):
                            match = _lookup_formula_citation(
                                retriever, expr_input, solve_for_input
                            )
                        if match:
                            st.markdown(
                                f"**Auto-Verified Textbook Source:** "
                                f"{match['book_title']}, PDF p. {match['pdf_page']} "
                                f"(`{match['section']}`)"
                            )
                            with st.expander("Supporting Textbook Passage"):
                                snippet = match["text"][:600] + (
                                    "..." if len(match["text"]) > 600 else ""
                                )
                                st.markdown(f"> {snippet}")
                        else:
                            st.warning(
                                "The formula's textbook source could not be verified from the indexed passages."
                            )
            except Exception as exc:
                st.error(f"Invalid input: {exc}")

if __name__ == "__main__":
    main()
