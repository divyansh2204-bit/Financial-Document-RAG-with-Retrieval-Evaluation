"""Tiny, clearly SYNTHETIC demonstration corpus for tests and demos.

Every page states that it is synthetic. Figures are invented placeholders and are NOT real filings.
The rupee sign is written as a backtick "`" on purpose, to imitate the font substitution seen in the
real reports and exercise `normalise_rupee`.
"""
from __future__ import annotations

from pathlib import Path

import pymupdf

SYNTHETIC_BANNER = "SYNTHETIC TEST DOCUMENT - NOT A REAL ANNUAL REPORT"

DEMO_DOCS = {
    "demo_fy2025": {
        "fy": "2024-25",
        "profit": "1,234.50",
        "deposits": "56,789.00",
        "prev_deposits": "50,100.00",
        "car": "17.4",
    },
    "demo_fy2026": {
        "fy": "2025-26",
        "profit": "1,410.25",
        "deposits": "61,002.75",
        "prev_deposits": "56,789.00",
        "car": "18.1",
    },
}


def _header_footer(page, fy: str, pno: int) -> None:
    page.insert_text((50, 30), f"Demo Bank Limited | Annual Report {fy}", fontsize=9)
    page.insert_text((280, 820), f"{pno}", fontsize=9)


def make_demo_pdf(path: Path, doc_id: str) -> Path:
    d = DEMO_DOCS[doc_id]
    fy = d["fy"]
    doc = pymupdf.open()
    # Page 1: cover
    p = doc.new_page()
    p.insert_text((50, 100), "DEMO BANK LIMITED", fontsize=20)
    p.insert_text((50, 130), f"Annual Report {fy}", fontsize=14)
    p.insert_text((50, 160), f"{SYNTHETIC_BANNER} (cover)", fontsize=11)
    p.insert_text((50, 180), "Demo Bank is a fictitious bank used only to test this software.", fontsize=10)
    # Page 2: prose
    p = doc.new_page()
    _header_footer(p, fy, 2)
    lines = [
        f"{SYNTHETIC_BANNER} (directors' report)",
        "Directors' Report",
        f"On a standalone basis, the net profit of Demo Bank for FY {fy} was `{d['profit']} crore.",
        f"The capital adequacy ratio of Demo Bank stood at {d['car']}% at the end of FY {fy}.",
        "Demo Bank opened a new demonstration branch on the planet Mars during the year.",
    ]
    for i, ln in enumerate(lines):
        p.insert_text((50, 80 + 18 * i), ln, fontsize=10)
    # Page 3: table (numeric) - rows laid out in columns to test row reconstruction
    p = doc.new_page()
    _header_footer(p, fy, 3)
    p.insert_text((50, 70), f"{SYNTHETIC_BANNER} (balance sheet)", fontsize=9)
    p.insert_text((50, 90), "STANDALONE BALANCE SHEET (` in crore)", fontsize=10)
    rows = [
        ("Particulars", "Schedule", "Current Year", "Previous Year"),
        ("Capital", "1", "100.00", "100.00"),
        ("Reserves and Surplus", "2", "9,876.50", "8,765.40"),
        ("Deposits", "3", d["deposits"], d["prev_deposits"]),
        ("Borrowings", "4", "4,321.00", "3,210.00"),
        ("Other Liabilities", "5", "1,111.11", "1,000.00"),
        ("Total", "", "76,111.36", "69,175.40"),
        ("Advances", "9", "45,678.90", "40,123.45"),
        ("Investments", "8", "20,202.02", "19,191.91"),
    ]
    for i, (a, b, c, e) in enumerate(rows):
        y = 120 + 16 * i
        p.insert_text((50, y), a, fontsize=9)
        p.insert_text((260, y), b, fontsize=9)
        p.insert_text((340, y), c, fontsize=9)
        p.insert_text((450, y), e, fontsize=9)
    # Page 4: intentionally blank (no extractable text) to test empty-page detection
    doc.new_page()
    # Page 5: more prose so chunking spans pages
    p = doc.new_page()
    _header_footer(p, fy, 5)
    filler = ("This synthetic paragraph describes the demonstration risk management framework of Demo Bank. "
              "It exists only to provide enough text for chunking tests across page boundaries. ")
    y = 80
    for i in range(30):
        p.insert_text((50, y), filler[: 95], fontsize=9)
        p.insert_text((50, y + 11), filler[95:190], fontsize=9)
        y += 24
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return path


def make_demo_corpus(directory: Path) -> list[Path]:
    return [make_demo_pdf(Path(directory) / f"{doc_id}.pdf", doc_id) for doc_id in DEMO_DOCS]
