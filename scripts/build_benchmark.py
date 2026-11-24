"""Validate benchmark gold evidence against extracted text and compute relevant chunk IDs per chunk set.

Writes data/benchmark/evidence_validation.json and data/benchmark/relevant_chunks.json.
Relevance comes from gold pages/anchors only (never from retrieval output).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bankrag.benchmark import (RELEVANCE_PATH, absence_checks, load_questions, relevant_chunks,  # noqa: E402
                               validate_evidence)
from bankrag.chunking import read_chunks_jsonl  # noqa: E402
from bankrag.config import BENCHMARK_DIR, PROCESSED_DIR  # noqa: E402
from bankrag.extract import load_pages  # noqa: E402

if __name__ == "__main__":
    qs = load_questions()
    pages = load_pages(PROCESSED_DIR / "pages.jsonl")
    rep = validate_evidence(qs, pages)
    bad = [r for r in rep if not (r["quote_found"] and r["anchor_found"])]
    absent = absence_checks(pages)
    (BENCHMARK_DIR / "evidence_validation.json").write_text(json.dumps(
        {"evidence": rep, "absence_checks": absent}, indent=2, ensure_ascii=False))
    print(f"{len(rep)} evidence items, {len(bad)} failing")
    for r in bad:
        print("  FAIL", r)
    for qid, hits in absent.items():
        print(f"absence check {qid}: {len(hits)} match(es)")
        for h in hits[:5]:
            print("   ", h[:260])
    rel = {}
    for path in sorted((PROCESSED_DIR / "chunks").glob("*.jsonl")):
        chunks = read_chunks_jsonl(path)
        rel[path.stem] = {q["id"]: relevant_chunks(q, chunks) for q in qs if q["answerable"]}
        empty = [qid for qid, v in rel[path.stem].items() if not v["passage"]]
        print(f"{path.stem}: questions without passage-level relevant chunk: {empty}")
    if rel:
        RELEVANCE_PATH.write_text(json.dumps(rel, indent=1))
    sys.exit(1 if bad else 0)
