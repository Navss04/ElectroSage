"""Unit tests for ChatPDF-integrated retrieval (tokenization, chunking, BM25, RRF)."""

from src.retrieval import chatpdf_rag as rag


def test_tokenize_preserves_electronics_terms():
    tokens = rag.tokenize("Find I_C when V_BE = 0.7V and R1 = 10k using KVL.")
    assert "0" in tokens or "7v" in tokens
    assert "kvl" in tokens


def test_chunk_blocks_never_span_pages():
    blocks = [
        {"page": 10, "text": "1.1 Introduction", "kind": "heading", "ocr": False},
        {"page": 10, "text": " ".join(["voltage"] * 40), "kind": "text", "ocr": False},
        {"page": 11, "text": " ".join(["current"] * 40), "kind": "text", "ocr": False},
    ]
    chunks, metas = rag.chunk_blocks(blocks, chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 2
    assert metas[0]["page"] == 10
    assert metas[1]["page"] == 11
    assert metas[0]["section"] == "1.1 Introduction"


def test_bm25_in_rag_store():
    store = rag.RAGStore()
    store.add_document("DC", ["Ohm's law states V = I R."], {"sha1": "1"}, [{"page": 30, "section": "Ohm", "type": "text"}])
    store.add_document("Semi", ["A silicon diode has a 0.7 V forward drop."], {"sha1": "2"}, [{"page": 63, "section": "Diodes", "type": "text"}])
    store.add_document("DC", ["Series resistors share the same current."], {"sha1": "3"}, [{"page": 74, "section": "Series", "type": "text"}])
    store.add_document("Semi", ["Bipolar junction transistors amplify current."], {"sha1": "4"}, [{"page": 158, "section": "BJT", "type": "text"}])

    from rank_bm25 import BM25Okapi
    store.bm25 = BM25Okapi([rag.tokenize(store.index_text(i)) or ["∅"] for i in range(len(store.chunks))])
    scores = store.bm25.get_scores(rag.tokenize("silicon diode forward"))
    assert int(scores.argmax()) == 1
