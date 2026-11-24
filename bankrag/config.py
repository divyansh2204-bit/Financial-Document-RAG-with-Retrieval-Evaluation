"""Central configuration. Values come from environment variables / `.env` with safe defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
METADATA_DIR = ROOT / "data" / "metadata"
PROCESSED_DIR = ROOT / "data" / "processed"   # git-ignored: extracted text, chunks
CACHE_DIR = ROOT / "data" / "cache"           # git-ignored: embeddings, FAISS indexes
BENCHMARK_DIR = ROOT / "data" / "benchmark"
RESULTS_DIR = ROOT / "results"
MANIFEST_PATH = METADATA_DIR / "manifest.csv"

EMBEDDING_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
}
CHUNK_SIZES = (250, 500, 1000)  # 250 = control that fits both models' input limits
TOP_KS = (3, 5, 10)

BANK_NAMES = {
    "sbi": "State Bank of India",
    "hdfc": "HDFC Bank",
    "icici": "ICICI Bank",
    "axis": "Axis Bank",
    "kotak": "Kotak Mahindra Bank",
}


def model_key(model_name: str) -> str:
    """Short filesystem-safe key for a model name (e.g. 'minilm')."""
    for k, v in EMBEDDING_MODELS.items():
        if model_name in (k, v):
            return k
    return model_name.replace("/", "__")


def resolve_model_name(name: str) -> str:
    return EMBEDDING_MODELS.get(name, name)


def overlap_for(chunk_size: int) -> int:
    """Documented overlap strategy: 15% of chunk size, rounded (250->38, 500->75, 1000->150)."""
    return round(chunk_size * 0.15)


@dataclass
class Settings:
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
    temperature: float = field(default_factory=lambda: float(os.getenv("OLLAMA_TEMPERATURE", "0.0")))
    num_ctx: int = field(default_factory=lambda: int(os.getenv("OLLAMA_NUM_CTX", "16384")))
    timeout_s: float = field(default_factory=lambda: float(os.getenv("OLLAMA_TIMEOUT_S", "300")))
    embedding_model: str = field(
        default_factory=lambda: resolve_model_name(os.getenv("EMBEDDING_MODEL", EMBEDDING_MODELS["mpnet"]))
    )
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "1000")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    retrieval_mode: str = field(default_factory=lambda: os.getenv("RETRIEVAL_MODE", "dense"))
    device: str = field(default_factory=lambda: os.getenv("EMBEDDING_DEVICE", "auto"))


def get_device(pref: str = "auto") -> str:
    if pref in ("cpu", "mps", "cuda"):
        return pref
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # pragma: no cover
        pass
    return "cpu"
