"""Deterministic extraction of bank and financial-year mentions from a question.

Twenty annual reports of five banks share very similar vocabulary ("net interest income", "CASA ratio"),
so pure semantic search often returns the right kind of passage from the wrong bank or year. When a
question names a bank and/or a financial year we restrict FAISS search to the matching documents.
This is a metadata filter, not a model: its behaviour is fully predictable and is evaluated separately
(retrieval with and without filters).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

BANK_ALIASES = {
    "sbi": [r"state bank of india", r"\bsbi\b", r"state bank"],
    "hdfc": [r"hdfc bank", r"\bhdfc\b"],
    "icici": [r"icici bank", r"\bicici\b"],
    "axis": [r"axis bank", r"\baxis\b"],
    "kotak": [r"kotak mahindra bank", r"kotak mahindra", r"\bkotak\b"],
}
_BANK_RES = {b: [re.compile(p, re.I) for p in pats] for b, pats in BANK_ALIASES.items()}

_FY_PATTERNS = [
    # FY2026, FY 2026, FY-2026
    (re.compile(r"\bFY\s*[-']?\s*(20\d{2})(?!\s*[-–]\s*\d)", re.I), lambda m: int(m.group(1))),
    # 2025-26, FY 2025-26, 2025–2026
    (re.compile(r"(?<!\d)(20\d{2})\s*[-–/]\s*(\d{2}|20\d{2})(?!\d)"), lambda m: _end_year(m.group(1), m.group(2))),
    # FY26, FY'26
    (re.compile(r"\bFY\s*'?(\d{2})\b", re.I), lambda m: 2000 + int(m.group(1))),
    # fiscal 2026 / fiscal year 2026 (ICICI Bank's own convention)
    (re.compile(r"\bfiscal\s+(?:year\s+)?(20\d{2})(?!\s*[-–]\s*\d)", re.I), lambda m: int(m.group(1))),
    # year ended / as at March 31, 2026 / 31st March, 2026 / March 2026
    (re.compile(r"march\s*(?:31(?:st)?)?,?\s*(20\d{2})", re.I), lambda m: int(m.group(1))),
    (re.compile(r"31(?:st)?\s+march,?\s*(20\d{2})", re.I), lambda m: int(m.group(1))),
]


def _end_year(a: str, b: str) -> int | None:
    start = int(a)
    end = int(b) if len(b) == 4 else (start // 100) * 100 + int(b)
    return end if end == start + 1 else None


@dataclass
class QueryFilters:
    banks: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)

    def doc_ids(self, available: list[str]) -> list[str] | None:
        """Matching doc_ids, [] if the question names documents that are not in the corpus, None if unfiltered."""
        if not self.banks and not self.years:
            return None
        out = []
        for d in available:
            bank, fy = d.split("_fy")[0], int(d.split("_fy")[1]) if "_fy" in d else None
            if self.banks and bank not in self.banks:
                continue
            if self.years and fy not in self.years:
                continue
            out.append(d)
        return out


def parse_query(question: str) -> QueryFilters:
    banks = [b for b, res in _BANK_RES.items() if any(r.search(question) for r in res)]
    years: list[int] = []
    for rx, fn in _FY_PATTERNS:
        for m in rx.finditer(question):
            y = fn(m)
            if y and 2000 < y < 2100 and y not in years:
                years.append(y)
    return QueryFilters(banks=banks, years=sorted(years))
