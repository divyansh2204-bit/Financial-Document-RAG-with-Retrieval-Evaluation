"""Extract all PDFs page by page -> data/processed/pages.jsonl (git-ignored) + results/extraction_summary.csv."""
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from bankrag.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR  # noqa: E402
from bankrag.extract import extract_corpus  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    recs = extract_corpus(RAW_DIR.glob("*.pdf"), PROCESSED_DIR / "pages.jsonl")
    rows = []
    for doc_id in sorted({r.doc_id for r in recs}):
        rr = [r for r in recs if r.doc_id == doc_id]
        fc = Counter(f for r in rr for f in r.flags)
        rows.append({
            "doc_id": doc_id, "pages": len(rr), "chars": sum(r.n_chars for r in rr),
            "table_like_pages": fc["table_like"], "empty_text_pages": fc["empty_text"],
            "image_only_pages": fc["image_only"], "low_text_pages": fc["low_text"],
            "garbled_pages": fc["garbled_glyphs"], "letter_spaced_heading_pages": fc["letter_spaced_heading"],
            "pages_with_unit_statement": sum(bool(r.units) for r in rr),
            "pages_standalone_hint": sum(r.basis_hint == "standalone" for r in rr),
            "pages_consolidated_hint": sum(r.basis_hint == "consolidated" for r in rr),
            "empty_page_numbers": " ".join(str(r.page) for r in rr if "empty_text" in r.flags),
        })
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "extraction_summary.csv", index=False)
    print(df.drop(columns=["empty_page_numbers"]).to_string())
    print(f"total pages {len(recs)}  elapsed {time.time() - t0:.1f}s")
