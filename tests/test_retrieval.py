from bankrag.index import ChunkIndex, build_index
from bankrag.query_parse import parse_query
from bankrag.retrieval import Retriever

from .conftest import HashEmbedder


def make_retriever(chunks):
    emb = HashEmbedder()
    return Retriever(ChunkIndex(build_index(emb.encode([c.text for c in chunks])), chunks), emb, "minilm")


def test_parse_query_banks_and_years():
    f = parse_query("What was HDFC Bank's net profit in FY2025-26?")
    assert f.banks == ["hdfc"] and f.years == [2026]
    f = parse_query("Compare SBI and Kotak Mahindra Bank deposits as on March 31, 2024")
    assert set(f.banks) == {"sbi", "kotak"} and f.years == [2024]
    assert parse_query("ICICI fiscal FY24 NIM").years == [2024]
    assert parse_query("Axis Bank FY 2023").years == [2023]
    assert parse_query("What is a CASA ratio?").banks == []


def test_filter_doc_ids():
    avail = ["sbi_fy2025", "sbi_fy2026", "hdfc_fy2026"]
    assert parse_query("SBI FY2026 profit").doc_ids(avail) == ["sbi_fy2026"]
    assert parse_query("SBI profit").doc_ids(avail) == ["sbi_fy2025", "sbi_fy2026"]
    assert parse_query("profit in FY2026").doc_ids(avail) == ["sbi_fy2026", "hdfc_fy2026"]
    assert parse_query("SBI profit FY2027").doc_ids(avail) == []
    assert parse_query("what is net interest margin").doc_ids(avail) is None


def test_retrieval_returns_relevant_page(demo_chunks):
    r = make_retriever(demo_chunks)
    res = r.retrieve("capital adequacy ratio of Demo Bank", k=3, use_filters=False)
    assert res.hits and any(2 in h.chunk.pages for h in res.hits)
    assert res.embed_ms >= 0 and res.search_ms >= 0


def test_retrieval_with_year_filter(demo_chunks):
    r = make_retriever(demo_chunks)
    res = r.retrieve("Demo Bank net profit FY2025-26", k=5)
    assert res.filters.years == [2026]
    assert res.hits and all(h.chunk.doc_id == "demo_fy2026" for h in res.hits)


def test_missing_document_flagged(demo_chunks):
    r = make_retriever(demo_chunks)
    res = r.retrieve("Demo Bank net profit FY2030", k=5)
    assert res.missing_documents and res.hits == []


def test_parse_query_formats_used_in_benchmark():
    assert parse_query("SBI standalone net profit for FY2025-26?").years == [2026]
    assert parse_query("Kotak CASA ratio in FY2022-23").years == [2023]
    assert parse_query("deposits at March 31, 2026").years == [2026]
    assert parse_query("as at 31st March 2026").years == [2026]
    assert parse_query("for fiscal 2026 ICICI").years == [2026]


def test_bm25_and_rrf():
    from bankrag.bm25 import BM25, rrf, tokenize
    assert tokenize("Net profit of ₹80,032 crore in the year") == ["net", "profit", "80032", "crore", "year"]
    bm = BM25(["casa ratio was 52.8%", "net profit grew", "the casa deposits"])
    top = bm.top_k("CASA ratio", 2)
    assert top[0][0] == 0 and len(top) == 2
    assert [i for i, _ in bm.top_k("casa", 5, allowed=__import__("numpy").array([1, 2]))] == [2]
    fused = rrf([[1, 2, 3], [3, 1]])
    assert fused[0][0] == 1 and {d for d, _ in fused} == {1, 2, 3}


def test_hybrid_and_bm25_modes(demo_chunks):
    r = make_retriever(demo_chunks)
    for mode in ("bm25", "hybrid"):
        res = r.retrieve("Demo Bank capital adequacy ratio FY2024-25", k=3, mode=mode)
        assert res.hits and all(h.chunk.doc_id == "demo_fy2025" for h in res.hits)
        assert any(2 in h.chunk.pages for h in res.hits)
    assert r.retrieve("Demo Bank deposits", k=2, mode="bm25").hits[0].score_type == "bm25"
    assert r.retrieve("zzzz qqqq", k=2, mode="bm25").hits == []  # no lexical match -> no hits
    import pytest
    with pytest.raises(ValueError):
        r.retrieve("x", mode="magic")
