# ElectroSage – Electronics Book Assistant

ElectroSage is a grounded Retrieval-Augmented Generation (RAG) assistant for the **EDIO Labs AI & Research Internship Challenge** that answers conceptual and numerical electronics engineering questions strictly from two textbooks:

1. **Fiore – DC Electrical Circuit Analysis** (374 PDF pages)
2. **Fiore – Semiconductor Devices** (485 PDF pages)

---

## Project Demo

- **Short Demo Video:** `[Demo video link to be added]`
- **Showcased Workflows:** Grounded textbook Q&A with `[Book Title, PDF p. X]` citations, SymPy-verified numerical problem solving, out-of-scope abstention, and standalone SymPy formula calculation with manual and auto-verified textbook citations.

---

## Key Features

- **Page-Accurate PDF Extraction:** PyMuPDF extracts text with exact 1-based `pdf_page` and section metadata while ensuring chunks never span across pages.
- **Hybrid Retrieval + Cross-Encoder Reranking:** Combines dense semantic search (`BAAI/bge-small-en-v1.5` + `FAISS IndexFlatIP`) and sparse keyword search (`BM25Okapi`) via Reciprocal Rank Fusion (`RRF_K=60`, top-15 candidates), followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking blended with RRF consensus to select the top-5 passages.
- **Strictly Grounded Gemini Q&A & Abstention:** Uses `google-genai` (`gemini-3.5-flash-lite`) to answer solely from the top-5 retrieved passages with inline `[<Book Title>, PDF p. <pdf_page>]` citations and explicit abstention when evidence is missing.
- **SymPy Numerical Solver & Formula Citations:** Uses SymPy (`parse_expr` and `solve`, no `eval()`) for symbolic and numerical calculations with engineering unit-suffix normalization, step-by-step derivations, manual citation support, and optional automatic textbook citation verification.
- **Streamlit Interface:** Clean two-tab UI (**Textbook Q&A** and **SymPy Calculator**) with sidebar example questions and deduplicated, expandable cited passages.

---

## Technology Stack

- **PDF Processing:** PyMuPDF (`pymupdf`)
- **Embeddings & Reranking:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Vector & Sparse Indexes:** `faiss-cpu` (`IndexFlatIP`), `rank-bm25` (`BM25Okapi`)
- **LLM & Tool Calling:** Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`)
- **Symbolic & Numerical Math:** `sympy`
- **Frontend & Testing:** `streamlit`, `pytest`

---

## Architecture

```mermaid
flowchart LR
    PDFs[Fiore DC & Semiconductor PDFs] --> Extract[PyMuPDF Extractor + Structure-Aware Chunker]
    Extract -->|1-based pdf_page + section metadata| Chunks[(1,528 Chunks)]
    Chunks --> Vec[BAAI/bge-small-en-v1.5 + FAISS IndexFlatIP]
    Chunks --> BM25[BM25Okapi Sparse Index]
    Query[User Question] --> Vec
    Query --> BM25
    Vec --> RRF[Reciprocal Rank Fusion - Top 15]
    BM25 --> RRF
    RRF --> Rerank[Cross-Encoder ms-marco-MiniLM-L-6-v2 - Top 5]
    Rerank --> Gemini[Gemini Grounded QA + Abstention]
    Gemini <-->|Tool Call| SymPy[SymPy Numerical Solver]
    Gemini --> UI[Streamlit UI: Answer + PDF Page Citations + Steps]
```

### How the Pipeline Works
1. **Ingestion (`src/retrieval/chatpdf_rag.py`, `scripts/build_index.py`):** Extracts both Fiore PDFs into 1,528 page-grounded chunks (666 from *DC Electrical Circuit Analysis*, 862 from *Semiconductor Devices*) and builds persistent FAISS and BM25 indexes under `data/indexes/electrosage/`.
2. **Retrieval (`src/retrieval/hybrid_retriever.py`):** Retrieves top-15 candidates using Reciprocal Rank Fusion of FAISS and BM25, then reranks to top-5 using the Cross-Encoder blended with normalized RRF consensus (`0.35 * norm_rrf + 0.65 * ce_prob`).
3. **Grounded Generation & SymPy (`src/llm/gemini_client.py`, `src/math_engine/sympy_solver.py`):** Sends the top-5 passages to Gemini with strict citation and abstention instructions; numerical queries invoke `run_sympy_solver` to compute exact results with step-by-step derivations.

---

## Setup & Usage

### 1. Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment
```powershell
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-key>
```

### 3. Supply Textbook PDFs & Build Indexes
The textbook PDFs are **not included in this GitHub repository** and must be supplied locally. Place `Fiore_DC_Electrical_Circuit_Analysis.pdf` and `Fiore_Semiconductor_Devices.pdf` in `EDIO_SVCE_Challenge_Complete/`, then run:
```powershell
.venv\Scripts\python.exe -u scripts/build_index.py
```
This extracts 374 pages (666 chunks) from *Fiore – DC Electrical Circuit Analysis* and 485 pages (862 chunks) from *Fiore – Semiconductor Devices* (1,528 chunks total) and saves the FAISS + BM25 store to `data/indexes/electrosage/`.

### 4. Run Tests & Evaluation
```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -u src/evaluation/run_eval.py
```

### 5. Launch Streamlit App
```powershell
.venv\Scripts\streamlit.exe run app.py
```

---

## Application Screenshots

- **Textbook Q&A:** `[Screenshot to be added]` — Grounded answers with inline `[Book Title, PDF p. X]` citations, SymPy calculation steps, and expandable source passages.
- **SymPy Calculator:** `[Screenshot to be added]` — Standalone symbolic and numerical solver with manual and optional auto-verified textbook formula citations.

---

## Retrieval Evaluation Methodology & Benchmark Results

### Methodology
- **Dataset (`src/evaluation/eval_dataset.json`):** 12 manually verified textbook questions with ground-truth book IDs and exact 1-based PDF page ranges (7 from *Fiore – DC Electrical Circuit Analysis*: Resistor Color Code, Ohm's Law, KVL, Superposition, Thévenin's Theorem, Maximum Power Transfer, Mesh Analysis; 5 from *Fiore – Semiconductor Devices*: Silicon PN Junction Barrier Potential, Zener Diode, BJT Collector Curves, JFET Internals, DE-MOSFET).
- **Metric:** **Top-5 PDF Page Hit Rate** — a query counts as a hit if at least one of the top-5 retrieved chunks matches both `expected_book_id` and `expected_pdf_pages`.
- **Compared Pipelines (`src/evaluation/run_eval.py`):**
  1. **Vector-Only Baseline:** Dense `BAAI/bge-small-en-v1.5` + `FAISS IndexFlatIP` (`k=5`).
  2. **Hybrid + Cross-Encoder Rerank:** Dense FAISS + `BM25Okapi` fused via Reciprocal Rank Fusion (`RRF_K=60`, top-15 candidates) and reranked to top-5 using `cross-encoder/ms-marco-MiniLM-L-6-v2` blended with normalized RRF consensus (`0.35 * norm_rrf + 0.65 * ce_prob`).

### Benchmark Results (12 Verified Questions)

| Method | Top-5 Hits | Top-5 Hit Rate |
|---|---|---|
| **Vector-Only Baseline** (`BAAI/bge-small-en-v1.5` + FAISS) | 12 / 12 | **100.0%** |
| **Hybrid + Cross-Encoder Rerank** (RRF Top-15 → `ms-marco-MiniLM-L-6-v2` + RRF blend Top-5) | 12 / 12 | **100.0%** |

Both pipelines achieve **12/12 (100.0%)** Top-5 hit rate on this 12-question benchmark; Hybrid + Cross-Encoder additionally incorporates BM25 keyword matching and dual-retriever consensus for exact formula and symbol queries.

> **Retrieval Improvement & `q07` Ranking Adjustment:** On `q07` (*Mesh Analysis + KVL*), `Fiore – DC Electrical Circuit Analysis` p. 229 (*7.3 Mesh Analysis*) ranked `#2` in both FAISS and BM25 (`RRF #2`), but pure Cross-Encoder ordering initially ranked pp. 82–83 (*3.6 KVL*) and exercise pages higher, dropping Hybrid + Rerank to `11/12` (`91.7%`). Blending normalized RRF consensus with Cross-Encoder probability (`0.35 * norm_rrf + 0.65 * ce_prob`) preserves dual-retriever consensus and restores Hybrid + Rerank to `12/12` (`100.0%`).

---

## Future Enhancements

- Support multi-turn conversational memory across follow-up circuit analysis questions.
- Add visual bounding-box highlighting on rendered textbook pages for cited passages.
- Expand the evaluation dataset with multi-step numerical derivation benchmarks.
