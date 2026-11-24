"""Corpus validation and manifest creation.

Nothing here downloads anything. The PDFs in `data/raw/` were supplied by the project owner.
`source_url` is deliberately left as a placeholder for the owner to fill in.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

from .config import BANK_NAMES, MANIFEST_PATH, RAW_DIR

SOURCE_URL_PLACEHOLDER = "TO BE FILLED BY OWNER"
FILENAME_RE = re.compile(r"^(?P<bank>[a-z]+)_fy(?P<year>\d{4})\.pdf$")

# Strings used to confirm the identity of each bank from its own text.
BANK_PATTERNS = {
    "sbi": re.compile(r"State Bank of India|\bSBI\b"),
    "hdfc": re.compile(r"HDFC Bank", re.I),
    "icici": re.compile(r"ICICI Bank", re.I),
    "axis": re.compile(r"Axis Bank", re.I),
    "kotak": re.compile(r"Kotak Mahindra Bank", re.I),
}
MANIFEST_FIELDS = [
    "doc_id", "company", "bank_code", "financial_year", "fy_label", "document_type",
    "filename", "page_count", "sha256", "source_url",
]


def fy_label(fy_end_year: int) -> str:
    """FY2026 -> '2025-26' (April 2025 - March 2026)."""
    return f"{fy_end_year - 1}-{str(fy_end_year)[-2:]}"


def parse_filename(name: str) -> tuple[str, int]:
    m = FILENAME_RE.match(name)
    if not m:
        raise ValueError(f"Unexpected filename (want <bank>_fy<YYYY>.pdf): {name}")
    bank = m.group("bank")
    if bank not in BANK_NAMES:
        raise ValueError(f"Unknown bank code {bank!r} in {name}")
    return bank, int(m.group("year"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fy_regex(fy_end_year: int) -> re.Pattern:
    a, b = fy_end_year - 1, str(fy_end_year)[-2:]
    # 2025-26, 2025–26, 2025 - 26, 2025-2026
    return re.compile(rf"{a}\s*[-–—]\s*(?:{b}|{fy_end_year})\b")


@dataclass
class ValidationResult:
    doc_id: str
    filename: str
    bank_code: str
    company: str
    financial_year: int
    fy_label: str
    page_count: int
    sha256: str
    opened: bool = True
    bank_confirmed: bool = False
    year_confirmed: bool = False
    is_annual_report: bool = False
    has_financial_statements: bool = False
    first_report_page: int | None = None
    cover_letter_pages: list[int] = field(default_factory=list)
    expected_fy_mentions_first20: int = 0
    other_fy_mentions_first20: dict = field(default_factory=dict)
    other_bank_mentions_first10: dict = field(default_factory=dict)
    empty_text_pages: list[int] = field(default_factory=list)
    low_text_pages: list[int] = field(default_factory=list)
    image_only_pages: list[int] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    evidence: str = ""

    @property
    def ok(self) -> bool:
        return self.opened and self.bank_confirmed and self.year_confirmed and self.is_annual_report


def validate_pdf(path: Path) -> ValidationResult:
    bank, year = parse_filename(path.name)
    doc = pymupdf.open(path)
    res = ValidationResult(
        doc_id=path.stem, filename=path.name, bank_code=bank, company=BANK_NAMES[bank],
        financial_year=year, fy_label=fy_label(year), page_count=doc.page_count, sha256=sha256_file(path),
    )
    texts = [p.get_text() for p in doc]
    for i, (page, t) in enumerate(zip(doc, texts), start=1):
        n = len(t.strip())
        if n < 30:
            res.empty_text_pages.append(i)
            if page.get_images():
                res.image_only_pages.append(i)
        elif n < 200:
            res.low_text_pages.append(i)

    head10 = "\n".join(texts[:10])
    head20 = "\n".join(texts[:20])
    res.bank_confirmed = len(BANK_PATTERNS[bank].findall(head10)) >= 2
    res.other_bank_mentions_first10 = {
        b: len(p.findall(head10)) for b, p in BANK_PATTERNS.items() if b != bank and p.findall(head10)
    }
    res.expected_fy_mentions_first20 = len(_fy_regex(year).findall(head20))
    others = {}
    for y in range(year - 4, year + 2):
        if y != year:
            c = len(_fy_regex(y).findall(head20))
            if c:
                others[fy_label(y)] = c
    res.other_fy_mentions_first20 = others
    # The year is confirmed if the expected FY label is the most frequent FY label in the opening pages.
    res.year_confirmed = res.expected_fy_mentions_first20 > 0 and all(
        res.expected_fy_mentions_first20 >= c for c in others.values()
    )
    res.is_annual_report = bool(re.search(r"annual\s+report", head20, re.I))

    full_lower_counts = Counter()
    for t in texts:
        tl = t.lower()
        for key in ("balance sheet", "profit and loss", "independent auditor"):
            if key in tl:
                full_lower_counts[key] += 1
    res.has_financial_statements = all(full_lower_counts[k] > 0 for k in ("balance sheet", "profit and loss", "independent auditor"))

    # Stock-exchange cover letters precede the report in BSE filings.
    letter_re = re.compile(r"(Dear\s+Sir|Madam\s*/\s*Sir|Listing Department|Corporate Relationship Department)", re.I)
    for i, t in enumerate(texts[:8], start=1):
        if letter_re.search(t):
            res.cover_letter_pages.append(i)
    res.first_report_page = (max(res.cover_letter_pages) + 1) if res.cover_letter_pages else 1

    flat = re.sub(r"\s+", " ", "\n".join(texts[:3]))
    m = re.search(r"annual\s+report", flat, re.I)
    res.evidence = flat[max(0, m.start() - 80): m.end() + 100].strip() if m else flat[:160]

    if res.page_count < 150:
        res.flags.append(f"possibly partial: only {res.page_count} pages")
    if not res.bank_confirmed:
        res.flags.append("bank name not confirmed in first 10 pages")
    if not res.year_confirmed:
        res.flags.append(f"FY {res.fy_label} not the dominant year label in first 20 pages")
    if not res.is_annual_report:
        res.flags.append("'annual report' not found in first 20 pages")
    if not res.has_financial_statements:
        res.flags.append("financial statements not detected")
    if res.cover_letter_pages:
        res.flags.append(f"stock-exchange cover letter on PDF page(s) {res.cover_letter_pages}")
    if "error clarification" in head10.lower():
        res.flags.append("cover letter is an 'Error Clarification' re-filing of the report")
    if res.empty_text_pages:
        res.flags.append(f"{len(res.empty_text_pages)} page(s) with no extractable text")
    doc.close()
    return res


def validate_corpus(raw_dir: Path = RAW_DIR) -> list[ValidationResult]:
    return [validate_pdf(p) for p in sorted(raw_dir.glob("*.pdf"))]


def write_manifest(results: list[ValidationResult], path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in results:
            w.writerow({
                "doc_id": r.doc_id, "company": r.company, "bank_code": r.bank_code,
                "financial_year": f"FY{r.financial_year}", "fy_label": r.fy_label,
                "document_type": "Annual Report (BSE filing incl. exchange cover letter)",
                "filename": r.filename, "page_count": r.page_count, "sha256": r.sha256,
                "source_url": SOURCE_URL_PLACEHOLDER,
            })


def write_validation_report(results: list[ValidationResult], json_path: Path, md_path: Path) -> None:
    json_path.write_text(json.dumps([asdict(r) | {"ok": r.ok} for r in results], indent=2))
    lines = [
        "# Corpus validation report",
        "",
        "Generated by `scripts/validate_corpus.py`. Checks are automatic text heuristics on each PDF;",
        "they do not replace a human look at the documents.",
        "",
        "| doc_id | pages | bank ok | FY ok | annual report | fin. statements | empty pages | flags |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.doc_id} | {r.page_count} | {r.bank_confirmed} | {r.year_confirmed} | {r.is_annual_report} | "
            f"{r.has_financial_statements} | {len(r.empty_text_pages)} | {'; '.join(r.flags)} |"
        )
    lines += ["", "## Cover-letter subject lines (evidence of document identity)", ""]
    for r in results:
        lines.append(f"- **{r.doc_id}** (FY {r.fy_label}): {r.evidence}")
    lines += ["", "## Pages with no extractable text (PDF page numbers, 1-based)", ""]
    for r in results:
        img = f" — of which image-only: {r.image_only_pages}" if r.image_only_pages else ""
        lines.append(f"- **{r.doc_id}**: {r.empty_text_pages or 'none'}{img}")
    lines.append("")
    lines.append(f"Total pages: {sum(r.page_count for r in results)} across {len(results)} documents.")
    md_path.write_text("\n".join(lines) + "\n")
