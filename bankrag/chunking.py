"""Token-based chunking measured with the embedding model's own tokenizer.

Algorithm (per document):
1. Tokenise every page with the model's fast tokenizer (no special tokens) and keep each token's
   character offsets into the page text.
2. Concatenate tokens of all pages in reading order and slide a window of `chunk_size` tokens with a
   stride of `chunk_size - overlap` (overlap = 15% of chunk size, see `config.overlap_for`).
3. Chunk text is sliced from the ORIGINAL page text using the offsets (never decoded from token ids,
   which would lowercase text and lose the ₹ sign). Chunks may span a page break; every page the chunk
   touches is recorded (`pages`, `page_start`, `page_end`).
4. Chunks never span documents. A final short tail is merged into the previous window by starting the
   last window at `n_tokens - chunk_size`.

Chunk IDs are stable for a given extraction: `<doc_id>|<model_key>|c<chunk_size>|<index:05d>`.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .config import BANK_NAMES, MANIFEST_PATH, model_key, overlap_for, resolve_model_name
from .extract import PageRecord

# Maximum sequence length (including [CLS]/[SEP] or <s>/</s>) that each model actually embeds.
# Verified against SentenceTransformer(...).max_seq_length in tests/test_embeddings.py.
MODEL_MAX_SEQ = {"minilm": 256, "mpnet": 384}
SPECIAL_TOKENS = 2


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    company: str
    bank_code: str
    financial_year: str
    fy_label: str
    document_type: str
    filename: str
    source_url: str
    page_start: int
    page_end: int
    pages: list[int]
    chunk_index: int
    chunk_size: int
    overlap: int
    tokenizer: str
    n_tokens: int
    embedded_tokens: int
    embedded_fraction: float
    text: str
    flags: list[str] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    basis_hints: list[str] = field(default_factory=list)

    @property
    def page_ref(self) -> str:
        return f"p. {self.page_start}" if self.page_start == self.page_end else f"pp. {self.page_start}-{self.page_end}"


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def doc_metadata(doc_id: str, manifest: dict[str, dict]) -> dict:
    if doc_id in manifest:
        r = manifest[doc_id]
        return {
            "company": r["company"], "bank_code": r["bank_code"], "financial_year": r["financial_year"],
            "fy_label": r["fy_label"], "document_type": r["document_type"], "filename": r["filename"],
            "source_url": r["source_url"],
        }
    # Fallback for synthetic/test documents that are not in the manifest.
    bank = doc_id.split("_")[0]
    return {"company": BANK_NAMES.get(bank, bank), "bank_code": bank, "financial_year": "", "fy_label": "",
            "document_type": "unknown", "filename": f"{doc_id}.pdf", "source_url": ""}


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(resolve_model_name(model_name))
    tok.model_max_length = 10**9  # we only tokenise to count/slice; silence length warnings
    return tok


def max_content_tokens(model_name: str) -> int:
    return MODEL_MAX_SEQ[model_key(model_name)] - SPECIAL_TOKENS


def chunk_document(
    pages: Sequence[PageRecord], tokenizer, model_name: str, chunk_size: int, overlap: int | None = None,
    manifest: dict[str, dict] | None = None,
) -> list[Chunk]:
    if not pages:
        return []
    overlap = overlap_for(chunk_size) if overlap is None else overlap
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")
    doc_id = pages[0].doc_id
    meta = doc_metadata(doc_id, manifest if manifest is not None else load_manifest())
    mkey = model_key(model_name)
    limit = MODEL_MAX_SEQ.get(mkey, 512) - SPECIAL_TOKENS

    texts = [p.text for p in pages]
    enc = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
    toks: list[tuple[int, int, int]] = []  # (page_idx, char_start, char_end)
    for pi, offs in enumerate(enc["offset_mapping"]):
        toks.extend((pi, s, e) for s, e in offs if e > s)
    n = len(toks)
    if n == 0:
        return []
    stride = chunk_size - overlap
    starts = list(range(0, max(1, n - overlap), stride))
    if starts and starts[-1] + chunk_size > n and len(starts) > 1:
        starts[-1] = max(0, n - chunk_size)
        if starts[-1] <= starts[-2]:
            starts.pop()
    chunks = []
    for ci, s in enumerate(starts):
        window = toks[s: s + chunk_size]
        parts, page_ids = [], []
        cur_page, cur_start, cur_end = window[0]
        for pi, a, b in window[1:]:
            if pi == cur_page:
                cur_end = b
            else:
                parts.append(texts[cur_page][cur_start:cur_end])
                page_ids.append(cur_page)
                cur_page, cur_start, cur_end = pi, a, b
        parts.append(texts[cur_page][cur_start:cur_end])
        page_ids.append(cur_page)
        page_nums = [pages[i].page for i in page_ids]
        ntok = len(window)
        emb = min(ntok, limit)
        chunks.append(Chunk(
            chunk_id=f"{doc_id}|{mkey}|c{chunk_size}|{ci:05d}", doc_id=doc_id, **meta,
            page_start=page_nums[0], page_end=page_nums[-1], pages=page_nums, chunk_index=ci,
            chunk_size=chunk_size, overlap=overlap, tokenizer=resolve_model_name(model_name), n_tokens=ntok,
            embedded_tokens=emb, embedded_fraction=round(emb / ntok, 4), text="\n\n".join(parts),
            flags=sorted({f for i in page_ids for f in pages[i].flags}),
            units=sorted({u for i in page_ids for u in pages[i].units}),
            basis_hints=sorted({pages[i].basis_hint for i in page_ids if pages[i].basis_hint}),
        ))
    return chunks


def chunk_corpus(pages: Iterable[PageRecord], model_name: str, chunk_size: int, tokenizer=None) -> list[Chunk]:
    tokenizer = tokenizer or load_tokenizer(model_name)
    manifest = load_manifest()
    by_doc: dict[str, list[PageRecord]] = {}
    for p in pages:
        if p.text.strip():
            by_doc.setdefault(p.doc_id, []).append(p)
    out = []
    for doc_id in sorted(by_doc):
        out.extend(chunk_document(sorted(by_doc[doc_id], key=lambda p: p.page), tokenizer, model_name,
                                  chunk_size, manifest=manifest))
    return out


def write_chunks_jsonl(chunks: Iterable[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def read_chunks_jsonl(path: Path) -> list[Chunk]:
    with open(path) as f:
        return [Chunk(**json.loads(line)) for line in f]


def chunk_set_name(model_name: str, chunk_size: int) -> str:
    return f"{model_key(model_name)}_c{chunk_size}"
