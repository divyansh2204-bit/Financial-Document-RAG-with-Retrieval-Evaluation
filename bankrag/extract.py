"""Page-by-page PDF text extraction with cleaning and extraction-quality flags.

Design notes (see docs/ARCHITECTURE.md, "Extraction"):
* Prose pages use PyMuPDF's default block order, which follows columns correctly.
* Numeric / table-like pages are rebuilt row-by-row from word coordinates, because the default
  order emits one table cell per line and destroys row/column relationships. Large horizontal gaps
  become " | " so column boundaries stay visible. This is a heuristic: merged cells, wrapped labels
  and multi-column pages containing a table can still be mis-assembled. Pages processed this way are
  flagged `table_like` and the flag travels with every chunk built from them.
* The Indian Rupee sign is drawn with custom fonts in these PDFs and extracts as "`" (most banks) or
  "H" (Kotak). We normalise both to "₹" with narrow, documented rules (see `normalise_rupee`).
* Repeated running headers/footers are removed, except lines that state the statement basis
  ("standalone"/"consolidated") or a unit, because those carry meaning.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


NUM_TOKEN = re.compile(r"^\(?[-–]?[\d,]+(?:\.\d+)?\)?%?$")
TABLE_NUMERIC_FRACTION = 0.15
ROW_GAP_PT = 15.0
HEADER_FOOTER_MIN_FRACTION = 0.25
HEADER_FOOTER_LINES = 3

UNIT_RE = re.compile(
    r"(?:₹|\bRs\.?|\bINR)\s*(?:in\s+)?(?P<u1>crores?|cr\.?|lakhs?|billions?|millions?|thousands?|'?000s?|‘000s)\b"
    r"|\((?P<u2>000s)\s+omitted\)|\bin\s+(?P<u3>crores?|billions?|millions?|lakhs?)\b",
    re.I,
)
BASIS_RE = re.compile(r"\b(standalone|consolidated)\b", re.I)


def normalise_rupee(text: str) -> str:
    """Map font-substituted rupee glyphs to '₹'.

    The reports draw ₹ with custom fonts; text extraction then yields "`" (most banks), "H" (SBI FY2024-25,
    Kotak), and occasionally "C", "J", "K", "I", "D", "R" or "L". Rules (deliberately narrow, so that e.g.
    "H1 2025" (first half) or "Tier I" are left alone):
    1. "`" -> ₹ everywhere (it is not used as punctuation in these reports).
    2. A standalone capital letter immediately followed by a comma-grouped amount and a unit word
       with no space ("C19,020 Crore", "J29,37,166 crore") -> ₹ ("Tier I 1,234 crore" is untouched).
    3. A standalone "H" immediately followed by a comma-grouped amount ("H61,79,694") -> ₹.
    4. A standalone "H" before a unit phrase ("(H in thousands)", "H in crore") -> ₹.
    Remaining stray glyphs are left unchanged and documented as an extraction limitation.
    """
    unit = r"(?i:crores?|cr\b|lakhs?|billions?|bn\b|millions?|thousands?)"
    grouped = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?"
    text = text.replace("`", "₹")
    text = re.sub(rf"(?<![A-Za-z0-9.])[A-Z](?={grouped}\s*{unit})", "₹", text)
    text = re.sub(rf"(?<![A-Za-z0-9.])H(?={grouped}\b)", "₹", text)
    text = re.sub(rf"(?<![A-Za-z0-9])H(?=\s*(?i:in)\s+{unit})", "₹", text)
    text = re.sub(rf"(?<![A-Za-z0-9.])H(?=\s?(?:{grouped}|\d+(?:\.\d+)?)\s*{unit})", "₹", text)
    return text


@dataclass
class PageRecord:
    doc_id: str
    page: int                      # 1-based physical page number in the PDF file
    text: str
    mode: str                      # "blocks" (prose order) or "rows" (row-reconstructed table)
    n_chars: int
    numeric_fraction: float
    flags: list[str] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    basis_hint: str = ""           # "standalone" / "consolidated" / "" from page header text


def _rows_from_words(words: list[tuple]) -> str:
    """Rebuild text lines by grouping words with overlapping vertical centres."""
    if not words:
        return ""
    words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows: list[list[tuple]] = []
    for w in words:
        yc = (w[1] + w[3]) / 2
        h = max(1.0, w[3] - w[1])
        if rows:
            last = rows[-1]
            lyc = sum((x[1] + x[3]) / 2 for x in last) / len(last)
            if abs(yc - lyc) <= 0.45 * h:
                last.append(w)
                continue
        rows.append([w])
    out = []
    for row in rows:
        row.sort(key=lambda w: w[0])
        parts = [row[0][4]]
        for prev, cur in zip(row, row[1:]):
            parts.append(" | " if cur[0] - prev[2] > ROW_GAP_PT else " ")
            parts.append(cur[4])
        out.append("".join(parts))
    return "\n".join(out)


def _detect_units(text: str) -> list[str]:
    found = []
    for m in UNIT_RE.finditer(text):
        u = (m.group("u1") or m.group("u2") or m.group("u3") or "").lower().strip("'‘.")
        u = {"crores": "crore", "cr": "crore", "lakhs": "lakh", "billions": "billion", "millions": "million",
             "thousands": "thousand", "000s": "thousand", "000": "thousand"}.get(u, u)
        if u and u not in found:
            found.append(u)
    return found


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _raw_pages(path: Path) -> list[dict]:
    import pymupdf  # lazy: only extraction needs it, not the live app

    doc = pymupdf.open(path)
    pages = []
    for i, page in enumerate(doc, start=1):
        words = page.get_text("words")
        n_num = sum(bool(NUM_TOKEN.match(w[4])) for w in words)
        frac = n_num / len(words) if words else 0.0
        table_like = frac >= TABLE_NUMERIC_FRACTION and n_num >= 20
        text = _rows_from_words(words) if table_like else page.get_text("text")
        pages.append({
            "page": i, "text": text, "mode": "rows" if table_like else "blocks", "numeric_fraction": round(frac, 3),
            "has_images": bool(page.get_images()), "n_words": len(words),
        })
    doc.close()
    return pages


def _find_repeated_lines(pages: list[dict]) -> set[str]:
    counts: Counter = Counter()
    for p in pages:
        lines = [ln for ln in p["text"].splitlines() if ln.strip()]
        edge = set(_norm_line(ln) for ln in lines[:HEADER_FOOTER_LINES] + lines[-HEADER_FOOTER_LINES:])
        counts.update(edge)
    threshold = max(3, HEADER_FOOTER_MIN_FRACTION * len(pages))
    return {ln for ln, c in counts.items() if c >= threshold and len(ln) < 90}


def extract_document(path: Path) -> list[PageRecord]:
    doc_id = path.stem
    pages = _raw_pages(path)
    for p in pages:
        p["text"] = normalise_rupee(p["text"])
    repeated = _find_repeated_lines(pages)
    records = []
    for p in pages:
        lines = p["text"].splitlines()
        nonblank = [i for i, ln in enumerate(lines) if ln.strip()]
        edge_idx = set(nonblank[:HEADER_FOOTER_LINES] + nonblank[-HEADER_FOOTER_LINES:])
        header_text = " ".join(lines[i] for i in nonblank[:6])
        kept = []
        for i, ln in enumerate(lines):
            s = ln.strip()
            if i in edge_idx:
                if re.fullmatch(r"\d{1,4}", s):          # bare page folio
                    continue
                if _norm_line(s) in repeated and not BASIS_RE.search(s) and not UNIT_RE.search(s):
                    continue
            kept.append(ln.rstrip())
        text = "\n".join(kept)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        flags = []
        n = len(text)
        if n < 30:
            flags.append("empty_text")
            if p["has_images"]:
                flags.append("image_only")
        elif n < 200:
            flags.append("low_text")
        if p["mode"] == "rows":
            flags.append("table_like")
        bad = text.count("�") + len(re.findall(r"\(cid:\d+\)", text)) + sum(0xE000 <= ord(c) <= 0xF8FF for c in text)
        if n and bad / n > 0.01:
            flags.append("garbled_glyphs")
        if re.search(r"\b(?:[A-Z] ){4,}[A-Z]\b", text):
            flags.append("letter_spaced_heading")
        bm = BASIS_RE.search(header_text)
        records.append(PageRecord(
            doc_id=doc_id, page=p["page"], text=text, mode=p["mode"], n_chars=n,
            numeric_fraction=p["numeric_fraction"], flags=flags, units=_detect_units(text),
            basis_hint=bm.group(1).lower() if bm else "",
        ))
    return records


def extract_corpus(paths: Iterable[Path], out_path: Path, workers: int = 6) -> list[PageRecord]:
    paths = sorted(paths)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_records: list[PageRecord] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for recs in ex.map(extract_document, paths):
            all_records.extend(recs)
    with open(out_path, "w") as f:
        for r in all_records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    return all_records


def load_pages(path: Path) -> list[PageRecord]:
    with open(path) as f:
        return [PageRecord(**json.loads(line)) for line in f]
