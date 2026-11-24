"""Retrieval evaluation: Hit Rate@K, MRR, latency for every built (model, chunk size) x (filters on/off).

Only answerable benchmark questions are scored (unsupported questions have no relevant chunks).
Relevance labels come from data/benchmark/relevant_chunks.json (gold pages/anchors, never retriever output).

Outputs: results/retrieval/per_question.csv, results/retrieval/summary.csv, results/retrieval/summary.json
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bankrag.benchmark import RELEVANCE_PATH, load_questions  # noqa: E402
from bankrag.config import CACHE_DIR, EMBEDDING_MODELS, RESULTS_DIR, TOP_KS  # noqa: E402
from bankrag.embeddings import embed_query  # noqa: E402
from bankrag.metrics import first_relevant_rank, group_coverage_at_k, latency_summary  # noqa: E402
from bankrag.retrieval import Retriever, available_chunk_sets  # noqa: E402

MAX_K = max(TOP_KS)
LATENCY_REPEATS = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filters", nargs="+", default=["on", "off"], choices=["on", "off"])
    ap.add_argument("--modes", nargs="+", default=["dense", "bm25", "hybrid"], choices=["dense", "bm25", "hybrid"])
    args = ap.parse_args()
    qs = [q for q in load_questions() if q["answerable"]]
    rel = json.loads(RELEVANCE_PATH.read_text())
    out_dir = RESULTS_DIR / "retrieval"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, sanity = [], []
    for mk, size in available_chunk_sets():
        name = f"{mk}_c{size}"
        if name not in rel:
            print(f"skip {name}: no relevance labels (run scripts/build_benchmark.py)")
            continue
        retr = Retriever.from_disk(EMBEDDING_MODELS.get(mk, mk), size)
        retr.retrieve("warm-up query about net interest income", k=MAX_K)  # exclude one-off warm-up cost
        # Sanity check: FAISS top-10 must equal an exact NumPy cosine ranking (guards the macOS OpenMP workaround).
        vecs = np.load(CACHE_DIR / name / "embeddings.npy")
        for q in qs[:5]:
            qv = embed_query(retr.model, q["question"])[0]
            expect = [retr.index.chunks[i].chunk_id for i in np.argsort(-(vecs @ qv))[:MAX_K]]
            got = [h.chunk.chunk_id for h in retr.index.search(qv, MAX_K)]
            if got != expect:
                raise SystemExit(f"FAISS/NumPy mismatch for {name} {q['id']}: {got[:3]} vs {expect[:3]}")
        sanity.append(name)
        del vecs
        for filt, mode in [(f, m) for f in args.filters for m in args.modes]:
            use = filt == "on"
            if mode == "bm25" and mk != "minilm":
                continue  # BM25 does not depend on the embedding model; chunk sets are identical in practice
            for q in qs:
                lat_e, lat_s = [], []
                for _ in range(LATENCY_REPEATS):
                    res = retr.retrieve(q["question"], k=MAX_K, use_filters=use, mode=mode)
                    lat_e.append(res.embed_ms)
                    lat_s.append(res.search_ms)
                ranked = [h.chunk.chunk_id for h in res.hits]
                ranked_docs = [h.chunk.doc_id for h in res.hits]
                gold_docs = sorted({ev["doc_id"] for ev in q["gold_evidence"]})
                groups = [{d} for d in gold_docs]
                r_pass = rel[name][q["id"]]["passage"]
                r_page = rel[name][q["id"]]["page"]
                for k in TOP_KS:
                    fp = first_relevant_rank(ranked, r_pass, k)
                    fg = first_relevant_rank(ranked, r_page, k)
                    rows.append({
                        "chunk_set": name, "model": mk if mode != "bm25" else "bm25", "chunk_size": size, "filters": filt,
                        "mode": mode, "qid": q["id"],
                        "question_type": q["question_type"], "k": k,
                        "n_relevant_passage": len(r_pass), "n_relevant_page": len(r_page),
                        "hit_passage": int(fp is not None), "rr_passage": 0.0 if fp is None else 1.0 / fp,
                        "hit_page": int(fg is not None), "rr_page": 0.0 if fg is None else 1.0 / fg,
                        "first_rank_passage": fp, "doc_coverage": group_coverage_at_k(ranked_docs, groups, k),
                        "top1_doc": ranked_docs[0] if ranked_docs else None, "top1_score": res.hits[0].score if res.hits else None,
                        "filter_doc_ids": ",".join(res.filter_doc_ids) if res.filter_doc_ids else "",
                        "embed_ms": statistics.median(lat_e), "search_ms": statistics.median(lat_s),
                        "latency_ms": statistics.median(lat_e) + statistics.median(lat_s),
                    })
            print(f"done {name} filters={filt} mode={mode}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_question.csv", index=False)
    summ = []
    for (cs, mk, size, filt, mode, k), g in df.groupby(["chunk_set", "model", "chunk_size", "filters", "mode", "k"]):
        lat = latency_summary(g["latency_ms"].tolist())
        summ.append({
            "chunk_set": cs, "model": mk, "chunk_size": size, "filters": filt, "mode": mode, "k": k,
            "n_questions": len(g),
            "hit_rate_passage": round(g["hit_passage"].mean(), 4), "mrr_passage": round(g["rr_passage"].mean(), 4),
            "hit_rate_page": round(g["hit_page"].mean(), 4), "mrr_page": round(g["rr_page"].mean(), 4),
            "doc_coverage": round(g["doc_coverage"].mean(), 4),
            "latency_mean_ms": round(lat["mean_ms"], 2), "latency_p50_ms": round(lat["p50_ms"], 2),
            "latency_p95_ms": round(lat["p95_ms"], 2), "embed_mean_ms": round(g["embed_ms"].mean(), 2),
            "search_mean_ms": round(g["search_ms"].mean(), 3),
        })
    sdf = pd.DataFrame(summ)
    sdf.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                      "faiss_numpy_check_passed": sanity, "rows": summ}, indent=2))
    print(sdf.to_string())


if __name__ == "__main__":
    main()
