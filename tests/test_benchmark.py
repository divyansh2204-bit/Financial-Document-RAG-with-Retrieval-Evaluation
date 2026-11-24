import json

import pytest

from bankrag.benchmark import QUESTIONS_PATH, load_questions, relevant_chunks
from bankrag.config import PROCESSED_DIR

QS = load_questions()


def test_benchmark_shape():
    assert len(QS) == 20
    assert len({q["id"] for q in QS}) == 20
    types = {q["question_type"] for q in QS}
    assert types == {"direct_retrieval", "comparison", "numerical_interpretation", "unsupported"}
    for q in QS:
        assert q["verification_status"] == "NEEDS HUMAN VERIFICATION"
        assert q["question"] and q["expected_answer"]
        if q["answerable"]:
            assert q["gold_evidence"], q["id"]
            for ev in q["gold_evidence"]:
                assert {"doc_id", "page", "evidence_quote", "anchor"} <= set(ev)
                assert ev["anchor"] in ev["evidence_quote"] or ev["anchor"].replace(" ", "") in ev["evidence_quote"].replace(" ", "")
        else:
            assert q["question_type"] == "unsupported" and not q["gold_evidence"]


def test_no_forbidden_claims_in_benchmark_text():
    text = QUESTIONS_PATH.read_text().lower()
    for phrase in ("hand-written", "manually verified", "human-reviewed"):
        assert phrase not in text


def test_relevance_from_gold_page_and_anchor(demo_chunks):
    q = {"gold_evidence": [{"doc_id": "demo_fy2025", "page": 3, "anchor": "56,789.00"}]}
    rel = relevant_chunks(q, demo_chunks)
    assert rel["passage"] and set(rel["passage"]) <= set(rel["page"])
    for cid in rel["page"]:
        c = next(c for c in demo_chunks if c.chunk_id == cid)
        assert c.doc_id == "demo_fy2025" and 3 in c.pages
    # the same number in the other document is NOT relevant (wrong document)
    assert not any(cid.startswith("demo_fy2026") for cid in rel["passage"])


@pytest.mark.corpus
def test_gold_quotes_exist_in_real_extraction():
    path = PROCESSED_DIR / "pages.jsonl"
    if not path.exists():
        pytest.skip("real corpus not extracted (run scripts/extract_corpus.py)")
    from bankrag.benchmark import validate_evidence
    from bankrag.extract import load_pages
    rep = validate_evidence(QS, load_pages(path))
    assert rep and all(r["quote_found"] and r["anchor_found"] for r in rep), [r for r in rep if not r["quote_found"]]
