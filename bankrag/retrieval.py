"""Query embedding + FAISS retrieval with optional bank/year metadata filters and latency measurement."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

from .chunking import chunk_set_name
from .config import CACHE_DIR, PROCESSED_DIR, resolve_model_name
from .embeddings import embed_query, load_model
from .index import ChunkIndex, SearchHit
from .query_parse import QueryFilters, parse_query


@dataclass
class RetrievalResult:
    question: str
    hits: list[SearchHit]
    filters: QueryFilters
    filter_doc_ids: list[str] | None   # None = unfiltered search
    embed_ms: float
    search_ms: float
    missing_documents: bool = False     # question named a bank/year that is not in the corpus
    notes: list[str] = field(default_factory=list)

    @property
    def total_ms(self) -> float:
        return self.embed_ms + self.search_ms


class Retriever:
    def __init__(self, index: ChunkIndex, model, model_name: str):
        self.index = index
        self.model = model
        self.model_name = resolve_model_name(model_name)

    @classmethod
    def from_disk(cls, model_name: str, chunk_size: int, device: str = "auto") -> "Retriever":
        return _cached_retriever(resolve_model_name(model_name), chunk_size, device)

    def retrieve(self, question: str, k: int = 5, use_filters: bool = True) -> RetrievalResult:
        filters = parse_query(question) if use_filters else QueryFilters()
        doc_ids = filters.doc_ids(self.index.doc_ids())
        notes = []
        t0 = time.perf_counter()
        q = embed_query(self.model, question)
        t1 = time.perf_counter()
        if doc_ids == []:
            notes.append(
                f"The question refers to bank(s) {filters.banks or 'any'} / FY {filters.years or 'any'}, "
                "but no matching annual report is in the corpus."
            )
            return RetrievalResult(question, [], filters, [], (t1 - t0) * 1000, 0.0, True, notes)
        hits = self.index.search(q, k, doc_ids=doc_ids)
        t2 = time.perf_counter()
        return RetrievalResult(question, hits, filters, doc_ids, (t1 - t0) * 1000, (t2 - t1) * 1000, False, notes)


@lru_cache(maxsize=6)
def _cached_retriever(model_name: str, chunk_size: int, device: str) -> Retriever:
    name = chunk_set_name(model_name, chunk_size)
    chunks_path = PROCESSED_DIR / "chunks" / f"{name}.jsonl"
    index_dir = CACHE_DIR / name
    if not (index_dir / "index.faiss").exists() or not chunks_path.exists():
        raise FileNotFoundError(
            f"No index for {name}. Build it with: python scripts/build_indexes.py "
            f"--models {name.split('_c')[0]} --sizes {chunk_size}"
        )
    return Retriever(ChunkIndex.load(index_dir, chunks_path), load_model(model_name, device), model_name)


def available_chunk_sets() -> list[tuple[str, int]]:
    """(model_key, chunk_size) pairs that have a built index on disk."""
    out = []
    if CACHE_DIR.exists():
        for d in sorted(CACHE_DIR.iterdir()):
            if (d / "index.faiss").exists() and "_c" in d.name:
                mk, size = d.name.rsplit("_c", 1)
                if (PROCESSED_DIR / "chunks" / f"{d.name}.jsonl").exists():
                    out.append((mk, int(size)))
    return out
