from bankrag.answer_eval import llm_judge, score_answer

from .conftest import FakeLLM

Q = {"id": "Q", "question": "Profit?", "question_type": "direct_retrieval", "answerable": True,
     "expected_answer": "₹80,032 crore", "required_numbers": [["80,032"]], "required_units": ["crore"],
     "gold_evidence": [{"doc_id": "sbi_fy2026", "page": 49}]}
U = {"id": "U", "question": "BoB profit?", "question_type": "unsupported", "answerable": False,
     "expected_answer": "n/a", "required_numbers": [], "required_units": [], "gold_evidence": []}


def res(answer, pages=(49,), doc="sbi_fy2026", abstained=False, checks=()):
    return {"answer": answer, "abstained": abstained,
            "citations": [{"doc_id": doc, "pages": list(pages)}] if pages else [], "number_checks": list(checks)}


def test_correct_answer():
    s = score_answer(Q, res("Net profit was ₹80,032 crore [S1]."))
    assert s["factual_correct"] and s["number_match"] and s["unit_match"] and s["citation_page_match"]


def test_indian_vs_western_grouping_counts_as_match():
    assert score_answer(Q, res("₹80032 crore [S1]"))["number_match"]


def test_wrong_number_and_wrong_page():
    s = score_answer(Q, res("₹70,901 crore [S1]", pages=(18,)))
    assert not s["factual_correct"] and not s["number_match"] and not s["citation_page_match"]
    assert s["citation_doc_match"]


def test_over_abstention():
    s = score_answer(Q, res("INSUFFICIENT_EVIDENCE: x", pages=(), abstained=True))
    assert s["over_abstention"] and not s["factual_correct"]


def test_unsupported_question_scoring():
    assert score_answer(U, res("INSUFFICIENT_EVIDENCE", pages=(), abstained=True))["correct_abstention"]
    s = score_answer(U, res("It was ₹17,789 crore", pages=(), checks=[
        {"number": "17,789", "in_cited_source": False, "in_any_retrieved": False}]))
    assert s["correct_abstention"] is False and s["n_unsupported_numbers"] == 1


def test_llm_judge_parses_json():
    j = llm_judge(FakeLLM('{"verdict": "correct", "reason": "matches"}'), Q, "₹80,032 crore")
    assert j == {"judge_verdict": "correct", "judge_reason": "matches"}
    assert llm_judge(FakeLLM("garbage"), Q, "x")["judge_verdict"] == "unparsed"
