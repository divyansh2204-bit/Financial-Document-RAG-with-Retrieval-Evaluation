"""Answer-quality scoring: transparent deterministic checks, plus an optional (disclosed) LLM judge.

Deterministic criteria (per question):
* number_match   – every group in `required_numbers` has at least one alternative that appears in the answer
                   (comparison ignores thousands separators, so "27,14,715" == "2714715").
* string_match   – every group in `required_strings` has an alternative in the answer (case-insensitive).
* unit_match     – at least one of `required_units` appears in the answer (case-insensitive).
* citation_page_match – at least one cited chunk is from a gold document AND covers a gold page.
* citation_doc_match  – at least one cited chunk is from a gold document.
* unsupported_numbers – numbers in the answer that occur in NONE of the retrieved passages
                   (excluding years); these are potential hallucinations or computed values.
* abstained / correct_abstention – for unanswerable questions the correct behaviour is to abstain.
* factual_correct (deterministic) – answerable, not abstained, number_match and string_match.
"""
from __future__ import annotations

import json
import re

from .citations import digits_key, extract_numbers
from .llm import LLMClient, LLMError

JUDGE_SYSTEM = """You grade answers to financial questions against a reference answer.
Return ONLY a JSON object: {"verdict": "correct" | "partially_correct" | "incorrect" | "abstained", "reason": "<one sentence>"}.
- "correct": the key facts and figures match the reference (same value and unit; formatting may differ).
- "partially_correct": some key facts match, but something important is missing or wrong.
- "incorrect": the key figure/fact is wrong, or the answer claims something the reference contradicts.
- "abstained": the answer says the information is not available.
Judge only against the reference answer; do not use outside knowledge."""


def _answer_number_keys(answer: str) -> set[str]:
    return {digits_key(n) for n in extract_numbers(answer, ignore_years=False)}


def score_answer(q: dict, result: dict) -> dict:
    ans = result.get("answer", "") or ""
    ans_l = ans.lower()
    keys = _answer_number_keys(ans)
    abstained = bool(result.get("abstained"))
    req_nums = q.get("required_numbers", [])
    req_str = q.get("required_strings", [])
    num_groups = [any(digits_key(alt) in keys for alt in grp) for grp in req_nums]
    str_groups = [any(alt.lower() in ans_l for alt in grp) for grp in req_str]
    units = q.get("required_units", [])
    gold = {(ev["doc_id"], ev["page"]) for ev in q.get("gold_evidence", [])}
    gold_docs = {d for d, _ in gold}
    cites = result.get("citations", [])
    cite_page = any((c["doc_id"], p) in gold for c in cites for p in c["pages"])
    cite_doc = any(c["doc_id"] in gold_docs for c in cites)
    checks = result.get("number_checks", [])
    unsupported = [c["number"] for c in checks if not c["in_any_retrieved"]]
    not_in_cited = [c["number"] for c in checks if not c["in_cited_source"]]
    answerable = q["answerable"]
    number_match = all(num_groups) if req_nums else None
    string_match = all(str_groups) if req_str else None
    out = {
        "qid": q["id"], "question_type": q["question_type"], "answerable": answerable, "abstained": abstained,
        "abstention_reason": result.get("abstention_reason"),
        "number_match": number_match, "number_groups_matched": f"{sum(num_groups)}/{len(num_groups)}" if req_nums else "",
        "string_match": string_match,
        "unit_match": (any(u.lower() in ans_l for u in units) if units else None),
        "citation_page_match": cite_page if answerable else None,
        "citation_doc_match": cite_doc if answerable else None,
        "n_citations": len(cites),
        "n_unsupported_numbers": len(unsupported), "unsupported_numbers": " ".join(unsupported),
        "n_numbers_not_in_cited": len(not_in_cited),
        "error": result.get("error"),
    }
    if answerable:
        ok = not abstained and (number_match is not False) and (string_match is not False) and (req_nums or req_str)
        out["factual_correct"] = bool(ok)
        out["correct_abstention"] = None
        out["over_abstention"] = abstained
    else:
        out["factual_correct"] = None
        out["correct_abstention"] = abstained
        out["over_abstention"] = None
    return out


def llm_judge(llm: LLMClient, q: dict, answer: str) -> dict:
    user = (f"Question: {q['question']}\n\nReference answer: {q['expected_answer']}\n\n"
            f"Answer to grade: {answer}\n\nJSON:")
    try:
        raw = llm.generate(JUDGE_SYSTEM, user)
    except LLMError as e:
        return {"judge_verdict": "error", "judge_reason": str(e)}
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    verdict = str(d.get("verdict", "unparsed")).strip().lower()
    return {"judge_verdict": verdict, "judge_reason": d.get("reason", raw[:200])}
