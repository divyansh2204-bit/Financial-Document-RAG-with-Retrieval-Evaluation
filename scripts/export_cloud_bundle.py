"""Export the default chunk set + index to deploy/bundle/ for the cloud demo, and verify the copy.

Nothing is re-indexed: the FAISS file is copied byte for byte and the chunk records are gzipped. The bundle is
then loaded and must return the same top-10 ids and scores as the original for all 20 benchmark questions.

Run:  .venv/bin/python scripts/export_cloud_bundle.py [--verify-only]
"""
import argparse
import csv
import gzip
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bankrag.benchmark import load_questions  # noqa: E402
from bankrag.bundle import (BUNDLE_DIR, BUNDLE_MODEL, BUNDLE_SET, CHUNKS_FILE, IDS_FILE, INDEX_FILE,  # noqa: E402
                            SOURCES_FILE, load_bundle_retriever)
from bankrag.chunking import load_manifest  # noqa: E402
from bankrag.config import CACHE_DIR, PROCESSED_DIR  # noqa: E402
from bankrag.retrieval import Retriever  # noqa: E402


def export() -> None:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    raw = (PROCESSED_DIR / "chunks" / f"{BUNDLE_SET}.jsonl").read_bytes()
    with open(BUNDLE_DIR / CHUNKS_FILE, "wb") as f, gzip.GzipFile("", "wb", 9, f, mtime=0) as gz:  # reproducible bytes
        gz.write(raw)
    for name in (INDEX_FILE, IDS_FILE):
        shutil.copyfile(CACHE_DIR / BUNDLE_SET / name, BUNDLE_DIR / name)
    with open(BUNDLE_DIR / SOURCES_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "bank", "financial_year", "fy_label", "filename", "page_count"])
        for r in load_manifest().values():
            w.writerow([r["doc_id"], r["company"], r["financial_year"], r["fy_label"], r["filename"], r["page_count"]])


def verify() -> int:
    """Number of (question, mode, filter) comparisons that were identical; raises SystemExit on any difference."""
    a, b = Retriever.from_disk(BUNDLE_MODEL, 1000, "cpu"), load_bundle_retriever()
    n = 0
    for q in load_questions():
        for mode in ("dense", "bm25", "hybrid"):
            for filters in (True, False):
                x, y = (r.retrieve(q["question"], k=10, use_filters=filters, mode=mode) for r in (a, b))
                if [(h.chunk, h.score) for h in x.hits] != [(h.chunk, h.score) for h in y.hits]:
                    raise SystemExit(f"bundle differs from the original: {q['id']} {mode} filters={filters}")
                n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    if not ap.parse_args().verify_only:
        export()
    for p in sorted(BUNDLE_DIR.iterdir()):
        print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.name}")
    print(f"verified: {verify()} searches identical (20 questions x dense/bm25/hybrid x filter on/off, top-10)")
