"""The cloud demo's data bundle (deploy/bundle/): one chunk set, its FAISS index and the list of reports."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

from .chunking import Chunk
from .config import EMBEDDING_MODELS, ROOT
from .embeddings import load_model
from .index import ChunkIndex, faiss
from .retrieval import Retriever

BUNDLE_DIR = ROOT / "deploy" / "bundle"
BUNDLE_SET = "mpnet_c1000"
BUNDLE_MODEL = EMBEDDING_MODELS["mpnet"]
CHUNKS_FILE, INDEX_FILE, IDS_FILE, SOURCES_FILE = "chunks.jsonl.gz", "index.faiss", "chunk_ids.json", "sources.csv"


def load_bundle_index(directory: Path = BUNDLE_DIR) -> ChunkIndex:
    with gzip.open(directory / CHUNKS_FILE, "rt", encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f]
    if json.loads((directory / IDS_FILE).read_text()) != [c.chunk_id for c in chunks]:
        raise ValueError("bundle: chunk ids do not match the index order")
    return ChunkIndex(faiss.read_index(str(directory / INDEX_FILE)), chunks)


def load_bundle_retriever(directory: Path = BUNDLE_DIR, device: str = "cpu") -> Retriever:
    return Retriever(load_bundle_index(directory), load_model(BUNDLE_MODEL, device), BUNDLE_MODEL)


def load_sources(directory: Path = BUNDLE_DIR) -> list[dict]:
    with open(directory / SOURCES_FILE, newline="") as f:
        return list(csv.DictReader(f))
