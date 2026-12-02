"""ElectroSage – Electronics Book Assistant Streamlit UI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import EVAL_RESULTS_PATH, GEMINI_MODEL, INDEX_DIR
from src.llm.gemini_client import GeminiQAClient
from src.math_engine.sympy_solver import solve_formula
from src.retrieval.hybrid_retriever import STORE_NAME, HybridRetriever

st.set_page_config(
    page_title="ElectroSage – Electronics Book Assistant",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading FAISS, BM25, and Cross-Encoder models...")
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


def main() -> None:
    st.title("⚡ ElectroSage – Electronics Book Assistant")
    st.caption(
        "Grounded RAG assistant for *Fiore – DC Electrical Circuit Analysis* & "
        "*Fiore – Semiconductor Devices* with Hybrid Retrieval, Cross-Encoder Reranking, and SymPy."
    )

    with st.sidebar:
        st.header("Configuration")
        api_key_input = st.text_input(
            "Gemini API Key",
            value=os.getenv("GEMINI_API_KEY", ""),
            type="password",
            help="Loaded from .env if set, or paste here for this session.",
        )
        retrieval_mode = st.radio(
            "Retrieval Mode",
            options=["Hybrid + Rerank (Top 15 → 5)", "Vector-Only Baseline (Top 5)"],
            index=0,
        )
        st.divider()
        st.markdown("**Example Questions**")
        examples = [
            "What does Ohm's law state and what are its units?",
            "State Kirchhoff's Voltage Law (KVL) and how it applies to a series loop.",
            "Calculate the current in a 2 kΩ resistor connected across a 12 V DC source.",
            "What is the barrier potential of a silicon PN junction diode at room temperature?",
            "What is the Fermi-Dirac equation for quantum chromodynamics?",
        ]
        for ex in examples:
            if st.button(ex, use_container_width=True):
                st.session_state["prefill_question"] = ex

    indexes_ready = (INDEX_DIR / STORE_NAME / "faiss.index").exists()
    if not indexes_ready:
        st.warning(
            "Indexes not found. Run `python scripts/build_index.py` first to extract PDFs and build FAISS/BM25."
        )
        return

    retriever = get_retriever()

    tab_chat, tab_calc, tab_eval = st.tabs(
        ["💬 Textbook Q&A", "🧮 SymPy Calculator", "📊 Retrieval Evaluation"]
    )

    with tab_chat:
        if "messages" not in st.session_state:
            st.session_state["messages"] = []

        for msg in st.session_state["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("calculations"):
                    with st.expander("🧮 SymPy Calculation Steps", expanded=True):
                        for calc in msg["calculations"]:
                            for step in calc["steps"]:
                                st.markdown(f"- {step}")
                            if calc.get("formula_source"):
                                st.caption(f"Formula source: {calc['formula_source']}")
                if msg.get("sources"):
                    with st.expander(f"📚 Cited Textbook Passages ({len(msg['sources'])})"):
                        for i, src in enumerate(msg["sources"], start=1):
                            st.markdown(
                                f"**[{i}] {src['book_title']} — PDF p. {src['pdf_page']}** "
                                f"(`{src['section']}`, score: `{src['score']:.4f}`)"
                            )
                            st.text(src["text"][:600] + ("..." if len(src["text"]) > 600 else ""))

        default_q = st.session_state.pop("prefill_question", "")
        user_q = st.chat_input("Ask a question about DC circuits or semiconductor devices...")
        query = user_q or default_q

        if query:
            st.session_state["messages"].append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving passages and generating grounded answer..."):
                    if retrieval_mode.startswith("Hybrid"):
                        retrieved = retriever.retrieve_hybrid(query)
                    else:
                        retrieved = retriever.retrieve_vector_only(query)

                    try:
                        qa_client = GeminiQAClient(api_key=api_key_input or None, model=GEMINI_MODEL)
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
                        answer_text = f"⚠️ Could not run Gemini QA: `{exc}`"
                        calcs_payload = []

                    st.markdown(answer_text)
                    if calcs_payload:
                        with st.expander("🧮 SymPy Calculation Steps", expanded=True):
                            for calc in calcs_payload:
                                for step in calc["steps"]:
                                    st.markdown(f"- {step}")
                                if calc.get("formula_source"):
                                    st.caption(f"Formula source: {calc['formula_source']}")

                    sources_payload = [
                        {
                            "book_title": r.chunk.book_title,
                            "pdf_page": r.chunk.pdf_page,
                            "section": r.chunk.section,
                            "score": r.score,
                            "text": r.chunk.text,
                        }
                        for r in retrieved
                    ]
                    with st.expander(f"📚 Cited Textbook Passages ({len(sources_payload)})"):
                        for i, src in enumerate(sources_payload, start=1):
                            st.markdown(
                                f"**[{i}] {src['book_title']} — PDF p. {src['pdf_page']}** "
                                f"(`{src['section']}`, score: `{src['score']:.4f}`)"
                            )
                            st.text(src["text"][:600] + ("..." if len(src["text"]) > 600 else ""))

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
        expr_input = st.text_input("Formula or Equation", value="V = I * R")
        vars_input = st.text_input("Known Variables (JSON)", value='{"V": 12, "R": 2000}')
        col1, col2, col3 = st.columns(3)
        solve_for_input = col1.text_input("Solve For (if equation)", value="I")
        unit_input = col2.text_input("Output Unit", value="A")
        source_input = col3.text_input(
            "Formula Source Citation",
            value="Fiore – DC Electrical Circuit Analysis, PDF p. 32",
        )
        if st.button("Compute with SymPy"):
            try:
                parsed_vars = {str(k): float(v) for k, v in json.loads(vars_input).items()}
                res = solve_formula(
                    expression=expr_input,
                    variables=parsed_vars,
                    solve_for=solve_for_input or None,
                    unit=unit_input,
                    formula_source=source_input,
                )
                if res.error:
                    st.error(res.error)
                else:
                    for step in res.steps:
                        st.markdown(f"- {step}")
                    if res.formula_source:
                        st.caption(f"Source: {res.formula_source}")
            except Exception as exc:
                st.error(f"Invalid input: {exc}")

    with tab_eval:
        st.subheader("Vector-Only vs. Hybrid (+ Cross-Encoder) Evaluation")
        if EVAL_RESULTS_PATH.exists():
            with EVAL_RESULTS_PATH.open("r", encoding="utf-8") as f:
                report = json.load(f)
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Questions", report["total_questions"])
            c2.metric(
                "Vector-Only Top-5 Hit Rate",
                f"{report['vector_only_hit_rate'] * 100:.1f}%",
                f"{report['vector_only_hits']}/{report['total_questions']}",
            )
            c3.metric(
                "Hybrid + Rerank Top-5 Hit Rate",
                f"{report['hybrid_rerank_hit_rate'] * 100:.1f}%",
                f"{report['hybrid_rerank_hits']}/{report['total_questions']}",
            )
            st.dataframe(report["details"], use_container_width=True)
        else:
            st.info("Run `python src/evaluation/run_eval.py` to generate evaluation results.")


if __name__ == "__main__":
    main()
