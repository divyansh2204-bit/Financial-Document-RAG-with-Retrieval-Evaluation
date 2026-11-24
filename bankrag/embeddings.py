"""Sentence-Transformer embeddings with L2 normalisation and on-disk caching."""
from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import get_device, resolve_model_name


@lru_cache(maxsize=4)
def load_model(model_name: str, device: str = "auto"):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(resolve_model_name(model_name), device=get_device(device))


def embed_texts(model, texts: Sequence[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    """Encode and L2-normalise, so inner product == cosine similarity (used with faiss.IndexFlatIP)."""
    vecs = model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=show_progress)
    return np.ascontiguousarray(vecs, dtype=np.float32)


def embed_query(model, query: str) -> np.ndarray:
    return embed_texts(model, [query])


def texts_fingerprint(texts: Sequence[str], model_name: str) -> str:
    h = hashlib.sha256(resolve_model_name(model_name).encode())
    for t in texts:
        h.update(hashlib.sha256(t.encode()).digest())
    return h.hexdigest()[:16]


def cached_embeddings(texts: Sequence[str], model_name: str, cache_path: Path, device: str = "auto",
                      batch_size: int = 64) -> tuple[np.ndarray, dict]:
    """Return embeddings for `texts`, loading from `cache_path` (.npy) when the fingerprint matches."""
    fp = texts_fingerprint(texts, model_name)
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("fingerprint") == fp:
            return np.load(cache_path), meta | {"from_cache": True}
    model = load_model(model_name, device)
    t0 = time.perf_counter()
    vecs = embed_texts(model, texts, batch_size=batch_size, show_progress=True)
    elapsed = time.perf_counter() - t0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vecs)
    meta = {
        "fingerprint": fp, "model": resolve_model_name(model_name), "n": len(texts), "dim": int(vecs.shape[1]),
        "embedding_seconds": round(elapsed, 2), "device": str(model.device), "max_seq_length": model.max_seq_length,
        "batch_size": batch_size,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return vecs, meta | {"from_cache": False}
