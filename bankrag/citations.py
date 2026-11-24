"""Citation parsing/formatting and deterministic checks of numbers in generated answers."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .index import SearchHit

CITE_RE = re.compile(r"\[S(\d+)(?:\s*[,;]\s*S?(\d+))*\]")
CITE_ANY_RE = re.compile(r"S(\d+)")
FY_RANGE_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}\s*[-–/]\s*(?:\d{2}|(?:19|20)\d{2})(?!\d)")
NUMBER_RE = re.compile(r"(?<![\w.])[-–]?\d[\d,]*(?:\.\d+)?(?![\d])")


_BRACKET_RE = re.compile(r"[\[(]\s*(S\d+[^\[\]()]*)[\])]")


def parse_citation_ids(answer: str) -> list[int]:
    """Source numbers cited as [S1], [S1, S3], [S2; S4], (S1) or [S5, Table IV ...], in order of first appearance."""
    out: list[int] = []
    for m in _BRACKET_RE.finditer(answer):
        for n in re.findall(r"\bS(\d+)\b", m.group(1)):
            if int(n) not in out:
                out.append(int(n))
    return out


def strip_citations(answer: str) -> str:
    return _BRACKET_RE.sub(" ", answer)


def format_citation(hit: SearchHit, source_no: int | None = None) -> str:
    c = hit.chunk
    prefix = f"[S{source_no}] " if source_no is not None else ""
    return f"{prefix}{c.company}, Annual Report {c.fy_label} — {c.filename}, PDF {c.page_ref}"


def citation_record(hit: SearchHit, source_no: int) -> dict:
    c = hit.chunk
    return {
        "source": f"S{source_no}", "chunk_id": c.chunk_id, "doc_id": c.doc_id, "company": c.company,
        "fy_label": c.fy_label, "financial_year": c.financial_year, "filename": c.filename,
        "page_start": c.page_start, "page_end": c.page_end, "pages": c.pages, "page_ref": c.page_ref,
        "score": round(hit.score, 4), "label": format_citation(hit, source_no),
    }


def digits_key(num: str) -> str:
    """Normalise a numeric string for matching: drop grouping commas (Indian or Western), keep decimals."""
    s = num.replace(",", "").replace("–", "-").lstrip("-")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract_numbers(text: str, ignore_years: bool = True) -> list[str]:
    nums = []
    text = strip_citations(text)
    if ignore_years:  # financial-year labels such as "2025-26", "FY 2024-25", "2025–2026" are not claims
        text = FY_RANGE_RE.sub(" ", text)
    for m in NUMBER_RE.finditer(text):
        raw = m.group(0).strip(",")
        key = digits_key(raw)
        if not key or not any(ch.isdigit() for ch in key):
            continue
        if ignore_years and re.fullmatch(r"(19|20)\d{2}", key):
            continue
        nums.append(raw)
    return nums


@dataclass
class NumberCheck:
    number: str
    in_cited_source: bool
    in_any_retrieved: bool

    @property
    def status(self) -> str:
        if self.in_cited_source:
            return "found in cited source"
        if self.in_any_retrieved:
            return "found in a retrieved passage, but not in the cited one"
        return "NOT found in any retrieved passage"


def check_numbers(answer: str, cited_texts: list[str], all_texts: list[str]) -> list[NumberCheck]:
    """For every number in the answer, check whether it literally occurs in the cited / retrieved text."""
    cited_keys = {digits_key(n) for t in cited_texts for n in extract_numbers(t, ignore_years=False)}
    all_keys = {digits_key(n) for t in all_texts for n in extract_numbers(t, ignore_years=False)}
    out, seen = [], set()
    for n in extract_numbers(answer):
        k = digits_key(n)
        if k in seen:
            continue
        seen.add(k)
        out.append(NumberCheck(n, k in cited_keys, k in all_keys))
    return out


def number_checks_as_dicts(checks: list[NumberCheck]) -> list[dict]:
    return [asdict(c) | {"status": c.status} for c in checks]
