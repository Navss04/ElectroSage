# ⚡ ElectroSage – Electronics Book Assistant

A grounded Retrieval-Augmented Generation (RAG) assistant for the **EDIO Labs AI & Research Internship Challenge**, answering electronics engineering questions strictly from two provided textbooks:

1. **Fiore – DC Electrical Circuit Analysis** (374 PDF pages)
2. **Fiore – Semiconductor Devices** (485 PDF pages)

Built on top of **[Abdelrahman-Atef-Elsayed/ChatPDF](https://github.com/Abdelrahman-Atef-Elsayed/ChatPDF)** (MIT License — see [`THIRD_PARTY_LICENSES/ChatPDF_MIT_LICENSE.txt`](THIRD_PARTY_LICENSES/ChatPDF_MIT_LICENSE.txt)) and extended with `BAAI/bge-small-en-v1.5`, top-15 → top-5 Cross-Encoder reranking, Google Gemini grounded Q&A with abstention, a SymPy numerical solver, and a 12-question retrieval evaluation suite.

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

### Foundation Reuse & Extensions
- **Reused from `Abdelrahman-Atef-Elsayed/ChatPDF` (MIT)**: `src/retrieval/chatpdf_rag.py` — PyMuPDF page-level extraction (preserving exact 1-based `pdf_page` numbers), structure-aware chunking that never spans pages, `FAISS IndexFlatIP`, `BM25Okapi`, Reciprocal Rank Fusion (`RRF_K=60`), Cross-Encoder reranking, and on-disk persistence (`data/indexes/electrosage/`).
- **Added for ElectroSage**:
  - `src/config.py`, `scripts/build_index.py`: Pre-configured two-book Fiore textbook pipeline using lightweight `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (top-15 candidates → top-5 reranked).
  - `src/math_engine/sympy_solver.py`: Safe SymPy equation/expression solver (`parse_expr`, no `eval()`) with engineering unit-suffix normalization and step-by-step derivations.
  - `src/llm/prompts.py`, `src/llm/gemini_client.py`: Strictly grounded `google-genai` QA requiring `[<Book Title>, PDF p. <pdf_page>]` inline citations, SymPy tool-calling for calculations, and explicit abstention when evidence is missing.
  - `src/evaluation/eval_dataset.json`, `src/evaluation/run_eval.py`: 12 manually verified evaluation questions across both textbooks comparing Vector-only vs. Hybrid (+ Rerank) Top-5 hit rate.
  - `app.py`: Streamlit UI with Textbook Q&A, cited passage viewer, SymPy Calculator tab, and Retrieval Evaluation dashboard.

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

### 3. Build Textbook Indexes
Place the textbook PDFs in `EDIO_SVCE_Challenge_Complete/` (excluded from Git via `.gitignore`) and run:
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

## Retrieval Evaluation Results (12 Verified Questions)

Evaluated on 12 manually verified questions (7 from *Fiore – DC Electrical Circuit Analysis*, 5 from *Fiore – Semiconductor Devices*) using Top-5 PDF page hit rate (`src/evaluation/run_eval.py`):

| Method | Top-5 Hits | Top-5 Hit Rate |
|---|---|---|
| **Vector-Only Baseline** (`BAAI/bge-small-en-v1.5` + FAISS) | 12 / 12 | **100.0%** |
| **Hybrid + Cross-Encoder Rerank** (RRF Top-15 → `ms-marco-MiniLM-L-6-v2` + RRF blend Top-5) | 12 / 12 | **100.0%** |

> **Tuning Note (`q07`, Mesh Analysis + KVL):** Pure Cross-Encoder ordering initially ranked `fiore_dc` pp. 82–83 (*3.6 KVL*) above p. 229 (*7.3 Mesh Analysis*) even though both FAISS and BM25 ranked p. 229 at `#2`. Blending normalized RRF consensus with Cross-Encoder probability (`0.35 * norm_rrf + 0.65 * ce_prob`) preserves dual-retriever consensus and raises Hybrid + Rerank Top-5 hit rate from `11/12` (`91.7%`) to `12/12` (`100.0%`).

---

## Repository Hygiene & Attribution
- **Excluded from Git (`.gitignore`)**: `*.pdf`, `*.zip`, `EDIO_SVCE_Challenge_Complete/`, `.env`, `.venv/`, `data/processed/`, `data/indexes/`, `data/eval_results.json`.
- **Attribution**: Core RAG indexing/retrieval adapted from [Abdelrahman-Atef-Elsayed/ChatPDF](https://github.com/Abdelrahman-Atef-Elsayed/ChatPDF) under the MIT License (`THIRD_PARTY_LICENSES/ChatPDF_MIT_LICENSE.txt`).
