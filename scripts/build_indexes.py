"""Build chunk sets, embeddings and FAISS indexes for every (model, chunk size) and record statistics.

Outputs (git-ignored): data/processed/chunks/<model>_c<size>.jsonl, data/cache/<model>_c<size>/{embeddings.npy,index.faiss}
Outputs (committed):   results/index_stats.csv, results/index_stats.json

Usage: python scripts/build_indexes.py [--models minilm mpnet] [--sizes 250 500 1000]
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

from bankrag.chunking import (MODEL_MAX_SEQ, chunk_corpus, chunk_set_name, load_tokenizer,  # noqa: E402
                              write_chunks_jsonl)
from bankrag.config import CACHE_DIR, CHUNK_SIZES, EMBEDDING_MODELS, PROCESSED_DIR, RESULTS_DIR, overlap_for  # noqa: E402
from bankrag.embeddings import cached_embeddings, load_model  # noqa: E402
from bankrag.extract import load_pages  # noqa: E402
from bankrag.index import ChunkIndex, build_index  # noqa: E402


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(EMBEDDING_MODELS))
    ap.add_argument("--sizes", nargs="+", type=int, default=list(CHUNK_SIZES))
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    pages = load_pages(PROCESSED_DIR / "pages.jsonl")
    stats_path = RESULTS_DIR / "index_stats.json"
    all_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    for mk in args.models:
        model_name = EMBEDDING_MODELS[mk]
        tok = load_tokenizer(model_name)
        model = load_model(model_name)
        assert model.max_seq_length == MODEL_MAX_SEQ[mk], (model.max_seq_length, MODEL_MAX_SEQ[mk])
        n_params = sum(p.numel() for p in model.parameters())
        for size in args.sizes:
            name = chunk_set_name(model_name, size)
            print(f"== {name}", flush=True)
            t0 = time.perf_counter()
            chunks = chunk_corpus(pages, model_name, size, tokenizer=tok)
            t_chunk = time.perf_counter() - t0
            chunks_path = PROCESSED_DIR / "chunks" / f"{name}.jsonl"
            write_chunks_jsonl(chunks, chunks_path)
            rss_before = rss_mb()
            vecs, emeta = cached_embeddings([c.text for c in chunks], model_name, CACHE_DIR / name / "embeddings.npy",
                                            batch_size=args.batch_size)
            t1 = time.perf_counter()
            index = build_index(vecs)
            t_index = time.perf_counter() - t1
            ChunkIndex(index, chunks).save(CACHE_DIR / name)
            ntoks = np.array([c.n_tokens for c in chunks])
            emb = np.array([c.embedded_tokens for c in chunks])
            prev = all_stats.get(name, {})
            embed_s = emeta["embedding_seconds"] if not emeta["from_cache"] else prev.get("embedding_seconds",
                                                                                       emeta["embedding_seconds"])
            st = {
                "chunk_set": name, "model": model_name, "chunk_size": size, "overlap": overlap_for(size),
                "model_max_seq_length": MODEL_MAX_SEQ[mk], "max_content_tokens": MODEL_MAX_SEQ[mk] - 2,
                "dim": int(vecs.shape[1]), "n_params": int(n_params), "model_fp32_mb": round(n_params * 4 / 2**20, 1),
                "n_chunks": len(chunks), "tokens_mean": round(float(ntoks.mean()), 1),
                "tokens_p50": int(np.median(ntoks)), "tokens_min": int(ntoks.min()), "tokens_max": int(ntoks.max()),
                "share_chunks_truncated": round(float((ntoks > emb).mean()), 4),
                "mean_embedded_fraction": round(float((emb / ntoks).mean()), 4),
                "corpus_token_share_embedded": round(float(emb.sum() / ntoks.sum()), 4),
                "chunking_seconds": round(t_chunk, 2), "embedding_seconds": embed_s,
                "embedding_from_cache": emeta["from_cache"], "device": emeta.get("device", ""),
                "index_build_seconds": round(t_index, 3),
                "index_mb": round(index.ntotal * index.d * 4 / 2**20, 1),
                "embeddings_file_mb": round((CACHE_DIR / name / "embeddings.npy").stat().st_size / 2**20, 1),
                "process_rss_mb_after": round(rss_mb(), 0), "process_rss_mb_before_embedding": round(rss_before, 0),
            }
            all_stats[name] = st
            print(json.dumps(st), flush=True)
            stats_path.write_text(json.dumps(all_stats, indent=2))
            del vecs, index, chunks
            gc.collect()
        del model
        load_model.cache_clear()
        gc.collect()
    pd.DataFrame(list(all_stats.values())).to_csv(RESULTS_DIR / "index_stats.csv", index=False)


if __name__ == "__main__":
    main()
