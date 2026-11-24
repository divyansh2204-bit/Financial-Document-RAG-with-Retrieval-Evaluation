"""Shared fixtures. Tests use only the tiny SYNTHETIC demo corpus (bankrag/demo_corpus.py) and mock the LLM."""
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from bankrag.chunking import chunk_document
from bankrag.demo_corpus import make_demo_corpus
from bankrag.extract import extract_document

DEMO_MANIFEST = {
    "demo_fy2025": {"company": "Demo Bank (synthetic)", "bank_code": "demo", "financial_year": "FY2025",
                    "fy_label": "2024-25", "document_type": "Synthetic test document", "filename": "demo_fy2025.pdf",
                    "source_url": "synthetic"},
    "demo_fy2026": {"company": "Demo Bank (synthetic)", "bank_code": "demo", "financial_year": "FY2026",
                    "fy_label": "2025-26", "document_type": "Synthetic test document", "filename": "demo_fy2026.pdf",
                    "source_url": "synthetic"},
}


class HashEmbedder:
    """Deterministic offline stand-in for a SentenceTransformer: hashed bag of words, L2-normalised."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.device = "cpu"
        self.max_seq_length = 256

    def encode(self, texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class FakeLLM:
    """Mock LLM: returns a canned reply and records the prompts it received."""

    def __init__(self, reply: str = "", model: str = "fake-llm"):
        self.reply = reply
        self.model = model
        self.calls = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply(user) if callable(self.reply) else self.reply


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("demo_corpus")
    make_demo_corpus(d)
    return d


@pytest.fixture(scope="session")
def demo_pages(demo_dir):
    return {p.stem: extract_document(p) for p in sorted(demo_dir.glob("*.pdf"))}


@pytest.fixture(scope="session")
def minilm_tokenizer():
    try:
        from bankrag.chunking import load_tokenizer
        return load_tokenizer("minilm")
    except Exception as e:  # pragma: no cover - offline without HF cache
        pytest.skip(f"MiniLM tokenizer unavailable: {e}")


@pytest.fixture(scope="session")
def demo_chunks(demo_pages, minilm_tokenizer):
    chunks = []
    for doc_id, pages in demo_pages.items():
        chunks += chunk_document([p for p in pages if p.text.strip()], minilm_tokenizer, "minilm", 60,
                                 overlap=10, manifest=DEMO_MANIFEST)
    return chunks
