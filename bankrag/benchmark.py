"""Benchmark loading, gold-evidence validation and relevance labelling.

Relevance labels are derived ONLY from the gold page + anchor text, never from retriever output:
* passage-level relevant chunk: same document, the chunk covers the gold page, and the chunk text
  contains the evidence `anchor` (whitespace-normalised).
* page-level relevant chunk: same document and the chunk covers the gold page (more lenient).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .chunking import Chunk
from .config import BENCHMARK_DIR
from .extract import PageRecord

QUESTIONS_PATH = BENCHMARK_DIR / "questions.json"
RELEVANCE_PATH = BENCHMARK_DIR / "relevant_chunks.json"

# Absence checks for unsupported questions: (doc_ids or None for all, regex). A match would mean the
# question might be answerable after all, so build_benchmark.py reports it.
ABSENCE_CHECKS = {
    "Q18": (None, r"Bank of Baroda.{0,200}(net profit|profit after tax)|(net profit|profit after tax).{0,200}Bank of Baroda"),
    "Q19": (None, r"FY\s?2027|FY\s?2026-27|2026-27"),  # informational: may appear as dates of letters/future plans
    "Q20": (["hdfc_fy2026"], r"senior citizens?.{0,150}(\d+(\.\d+)?\s?%|per cent)|fixed deposit.{0,100}(interest rate|rate of interest).{0,60}\d"),
}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text())["questions"]


def validate_evidence(questions: list[dict], pages: list[PageRecord]) -> list[dict]:
    by_key = {(p.doc_id, p.page): norm(p.text) for p in pages}
    report = []
    for q in questions:
        for ev in q.get("gold_evidence", []):
            text = by_key.get((ev["doc_id"], ev["page"]), None)
            report.append({
                "id": q["id"], "doc_id": ev["doc_id"], "page": ev["page"],
                "page_found": text is not None,
                "quote_found": bool(text) and norm(ev["evidence_quote"]) in text,
                "anchor_found": bool(text) and norm(ev["anchor"]) in text,
            })
    return report


def absence_checks(pages: list[PageRecord]) -> dict[str, list[str]]:
    out = {}
    for qid, (docs, pattern) in ABSENCE_CHECKS.items():
        rx = re.compile(pattern, re.I | re.S)
        hits = []
        for p in pages:
            if docs and p.doc_id not in docs:
                continue
            m = rx.search(norm(p.text))
            if m:
                hits.append(f"{p.doc_id} p{p.page}: ...{norm(p.text)[max(0, m.start() - 60): m.end() + 60]}...")
        out[qid] = hits
    return out


def relevant_chunks(question: dict, chunks: list[Chunk]) -> dict[str, list[str]]:
    passage, page = [], []
    evs = question.get("gold_evidence", [])
    for c in chunks:
        ctext = None
        for ev in evs:
            if c.doc_id == ev["doc_id"] and ev["page"] in c.pages:
                if c.chunk_id not in page:
                    page.append(c.chunk_id)
                ctext = ctext if ctext is not None else norm(c.text)
                if norm(ev["anchor"]) in ctext and c.chunk_id not in passage:
                    passage.append(c.chunk_id)
    return {"passage": passage, "page": page}


def evidence_groups(question: dict, chunks_by_id: dict[str, Chunk]) -> list[set[str]]:
    """For multi-document questions: one group of acceptable (doc_id) evidence per document."""
    return [set([d]) for d in sorted({ev["doc_id"] for ev in question.get("gold_evidence", [])})]
