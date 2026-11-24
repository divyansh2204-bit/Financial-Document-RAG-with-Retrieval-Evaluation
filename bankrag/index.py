"""FAISS index (exact inner product on normalised vectors = cosine similarity) with metadata filtering."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

try:  # torch must be loaded before faiss on macOS (both bundle libomp); see bankrag/__init__.py
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    pass
import faiss  # noqa: E402
import numpy as np

# Single-query exact search over <40k vectors takes a few ms on one thread; using one thread avoids running
# faiss's bundled OpenMP runtime in parallel next to torch's (observed intermittent segfaults on macOS).
faiss.omp_set_num_threads(1)

from .chunking import Chunk, read_chunks_jsonl


def build_index(vectors: np.ndarray) -> faiss.Index:
    if vectors.ndim != 2:
        raise ValueError("vectors must be 2-D")
    norms = np.linalg.norm(vectors, axis=1)
    if len(norms) and not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError("vectors must be L2-normalised for cosine similarity with IndexFlatIP")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


@dataclass
class SearchHit:
    chunk: Chunk
    score: float     # cosine similarity in [-1, 1] (BM25 score when score_type == "bm25")
    rank: int        # 1-based
    score_type: str = "cosine"


class ChunkIndex:
    """A FAISS index plus the chunk records, aligned by row number."""

    def __init__(self, index: faiss.Index, chunks: Sequence[Chunk]):
        if index.ntotal != len(chunks):
            raise ValueError(f"index has {index.ntotal} vectors but {len(chunks)} chunks")
        self.index = index
        self.chunks = list(chunks)
        self._by_doc: dict[str, np.ndarray] = {}
        for i, c in enumerate(self.chunks):
            self._by_doc.setdefault(c.doc_id, []).append(i)
        self._by_doc = {k: np.array(v, dtype=np.int64) for k, v in self._by_doc.items()}
        self._row_of = {c.chunk_id: i for i, c in enumerate(self.chunks)}

    @property
    def dim(self) -> int:
        return self.index.d

    def doc_ids(self) -> list[str]:
        return sorted(self._by_doc)

    def rows_for(self, doc_ids: Sequence[str] | None) -> np.ndarray | None:
        if not doc_ids:
            return None
        rows = [self._by_doc[d] for d in doc_ids if d in self._by_doc]
        return np.concatenate(rows) if rows else np.array([], dtype=np.int64)

    def cosine(self, query_vec: np.ndarray, row: int) -> float:
        return float(self.index.reconstruct(int(row)) @ query_vec.reshape(-1))

    def search_rows(self, query_vec: np.ndarray, k: int, doc_ids: Sequence[str] | None = None) -> list[tuple[int, float]]:
        """Like search() but returns (row, cosine) pairs."""
        return [(self._row_of[h.chunk.chunk_id], h.score) for h in self.search(query_vec, k, doc_ids)]

    def search(self, query_vec: np.ndarray, k: int, doc_ids: Sequence[str] | None = None) -> list[SearchHit]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        params = None
        if doc_ids:
            rows = [self._by_doc[d] for d in doc_ids if d in self._by_doc]
            if not rows:
                return []
            sel_ids = np.concatenate(rows)
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(sel_ids))
            k = min(k, len(sel_ids))
        else:
            k = min(k, self.index.ntotal)
        scores, ids = self.index.search(q, k, params=params) if params else self.index.search(q, k)
        hits = []
        for rank, (s, i) in enumerate(zip(scores[0], ids[0]), start=1):
            if i < 0:
                continue
            hits.append(SearchHit(chunk=self.chunks[int(i)], score=float(s), rank=rank))
        return hits

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "chunk_ids.json").write_text(json.dumps([c.chunk_id for c in self.chunks]))

    @classmethod
    def load(cls, directory: Path, chunks_path: Path) -> "ChunkIndex":
        index = faiss.read_index(str(directory / "index.faiss"))
        chunks = read_chunks_jsonl(chunks_path)
        ids = json.loads((directory / "chunk_ids.json").read_text())
        if ids != [c.chunk_id for c in chunks]:
            raise ValueError(f"chunk order mismatch between {directory} and {chunks_path}; rebuild the index")
        return cls(index, chunks)
