# Architecture

```
data/raw/*.pdf  (20 annual reports, owner-supplied, git-ignored)
      │
      ▼  scripts/validate_corpus.py ── bankrag/corpus.py
data/metadata/manifest.csv, VALIDATION_REPORT.md        (bank/year/doc-type checks, sha256, empty pages)
      │
      ▼  scripts/extract_corpus.py ── bankrag/extract.py
data/processed/pages.jsonl                              (one record per PDF page: text, mode, flags, units, basis hint)
      │
      ▼  scripts/build_indexes.py ── bankrag/chunking.py, embeddings.py, index.py
data/processed/chunks/<model>_c<size>.jsonl             (chunk export with full metadata — reusable by other projects)
data/cache/<model>_c<size>/{embeddings.npy, index.faiss, chunk_ids.json}
results/index_stats.csv                                 (dims, chunk counts, truncation, timing, memory)
      │
      ▼  bankrag/retrieval.py (query filters + dense / BM25 / hybrid) ── bankrag/query_parse.py, bm25.py
      ▼  bankrag/prompting.py (context assembly + grounded prompt)
      ▼  bankrag/llm.py (Ollama HTTP, qwen2.5:7b by default)
      ▼  bankrag/citations.py (citation parsing, number verification)
bankrag/pipeline.py: answer(question) -> {answer, citations, retrieved_chunks, abstained, warnings, number_checks, ...}
      │
      ├── app/streamlit_app.py           (UI)
      └── scripts/run_retrieval_eval.py, run_answer_eval.py, make_plots.py  (evaluation → results/)
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Paths, model names, chunk sizes, overlap rule, `.env` settings, device selection (MPS → CUDA → CPU). |
| `corpus.py` | Validates each PDF (opens it, confirms bank name + FY label + "annual report" in opening pages, detects financial statements, cover letters, empty pages), writes the manifest. Never downloads anything; `source_url` is a placeholder. |
| `extract.py` | Page-by-page text extraction with PyMuPDF; table-like pages rebuilt row-by-row from word coordinates; ₹ glyph normalisation; repeated header/footer removal; per-page flags. |
| `chunking.py` | Token windows measured with the embedding model's own tokenizer; chunk text sliced from the original text through offset mappings; stable IDs; page lists; embedded-token accounting. |
| `embeddings.py` | Sentence-Transformers encode with L2 normalisation; on-disk cache keyed by a fingerprint of model + texts. |
| `index.py` | `faiss.IndexFlatIP` over unit vectors (exact cosine search), metadata-filtered search via `IDSelectorBatch`, save/load with order check. |
| `query_parse.py` | Deterministic bank/FY detection in the question → document filter. |
| `bm25.py` | Okapi BM25 and Reciprocal Rank Fusion implemented with NumPy (lexical baseline / hybrid). |
| `retrieval.py` | `Retriever.retrieve(question, k, use_filters, mode)` with latency measurement; detects questions about documents that are not in the corpus. |
| `prompting.py` | System prompt (grounding, citation, unit, standalone/consolidated and abstention rules) and context assembly with source headers. |
| `llm.py` | Ollama client behind a small `LLMClient` protocol (mockable). |
| `citations.py` | `[S#]` parsing, citation records, number extraction and verification against cited/retrieved text. |
| `pipeline.py` | Orchestration and the stable `answer()` function. |
| `benchmark.py` | Loads questions, validates gold evidence against extracted text, derives relevance labels from gold pages. |
| `metrics.py` | Hit@K, reciprocal rank, MRR, evidence coverage, latency summaries. |
| `answer_eval.py` | Deterministic answer scoring + optional LLM judge. |
| `demo_corpus.py` | Generates the tiny synthetic PDFs used by tests. |

## Key design decisions

### Extraction
* **Page is the unit of provenance.** Every page record keeps `doc_id` and the 1-based *physical* PDF page
  number. Printed folios differ (each BSE filing starts with a stock-exchange cover letter), so citations say
  "PDF p. N" to avoid ambiguity.
* **Tables.** PyMuPDF's default output emits one table cell per line, which separates labels from values.
  Pages where ≥ 15 % of words (and ≥ 20 words) are numeric are rebuilt by grouping words whose vertical
  centres coincide, then joining them left-to-right with `" | "` where the horizontal gap exceeds 15 pt.
  This keeps "Deposits | 3 | 5975642,12,27 | 5382189,52,83" on one line. It is a heuristic: wrapped labels,
  merged header cells, and pages that mix two prose columns with a table can still be mis-assembled. Such
  pages carry the `table_like` flag, which travels into chunks and into the prompt ("machine-extracted
  table"), and the model is told that column alignment may be imperfect.
* **Rupee sign.** The reports draw ₹ with custom fonts; extraction yields `` ` `` (most reports), `H`
  (SBI FY2024–25, Kotak) and occasionally other capitals. Narrow regex rules map these to ₹ only next to
  amounts/unit words (so "H1 2025" or "Tier I" are untouched). Remaining ambiguous cases (a capital letter,
  a space, an amount, e.g. `R 1,234 crore`; a few dozen in the corpus) are left unchanged.
* **Headers/footers.** Lines in the first/last three lines of a page whose digit-normalised form repeats on
  ≥ 25 % of pages are dropped — except lines containing "standalone"/"consolidated" or a unit statement,
  because those carry meaning.

### Chunking
* Token windows over the concatenated tokens of a document (pages in order), stride = size − overlap,
  overlap = 15 % of size (250→38, 500→75, 1000→150). Chunks may cross a page break; each chunk lists every
  page it touches. The final window is shifted back so it is full length.
* Measured with **each model's own tokenizer**, so MiniLM and MPNet have separate chunk sets.
* Sizes: 500 and 1,000 (required) and **250 as a control** that fits inside both models' input limits
  (MiniLM: 256 positions − 2 special tokens = 254 content tokens; MPNet: 384 − 2 = 382).

### Retrieval
* Cosine similarity via inner product on L2-normalised vectors, `IndexFlatIP` (exact; the corpus is small
  enough — at most 32,325 vectors per index — that approximate indexes are unnecessary).
* **Metadata filter:** if the question names a bank and/or FY, search is restricted to those reports. If it
  names a report that does not exist (e.g. FY2027), the pipeline abstains without calling the LLM.
* **Modes:** `dense` (default, the required experiment), `bm25`, and `hybrid` (RRF of dense and BM25 top-50).

### Generation and grounding
* Sources are numbered `[S1]…[Sk]` with a header: bank, FY, filename, PDF pages, detected units,
  standalone/consolidated hint and the table flag.
* The system prompt requires: only the sources, a citation per claim, units copied as written, the
  statement basis when the source distinguishes it, no guessing of misaligned columns, and the exact
  token `INSUFFICIENT_EVIDENCE:` when the answer is not supported.
* **Post-generation checks (deterministic):** cited source numbers must exist; every number in the answer is
  checked for a verbatim occurrence (ignoring digit grouping) in the cited passages and in all retrieved
  passages. The UI labels figures that fail this check as *not verified*, and shows a warning when an answer
  has no valid citation.

### Interfaces for the follow-up QLoRA project
* `data/processed/chunks/<model>_c<size>.jsonl` — one JSON object per chunk with `chunk_id, doc_id, company,
  bank_code, financial_year, fy_label, document_type, filename, source_url, page_start, page_end, pages,
  chunk_index, chunk_size, overlap, tokenizer, n_tokens, embedded_tokens, embedded_fraction, text, flags,
  units, basis_hints`.
* `bankrag.pipeline.answer(question) -> dict` with keys `answer`, `citations` (list of dicts with `doc_id`,
  `filename`, `page_start`, `page_end`, `pages`, `page_ref`, `score`, `label`), `retrieved_chunks` (list of
  dicts incl. `text`, `score`, `rank`, page fields), plus `abstained`, `abstention_reason`, `warnings`,
  `number_checks`, `filters`, `retrieval_ms`, `generation_ms`, `config`, `error`.
* `RAGPipeline(retriever, llm, PipelineConfig(...))` for custom configurations (e.g. a fine-tuned generator
  served by Ollama is a drop-in `LLMClient`).

### Caching
Extraction output, chunk files, embeddings and indexes are written under `data/processed/` and `data/cache/`
(git-ignored). Embeddings are reused when the SHA-256 fingerprint of (model name + every chunk text)
matches, so changing extraction or chunking invalidates the cache automatically.

### Platform note (macOS)
The pip wheels of `torch` and `faiss-cpu` each bundle `libomp.dylib`. Loading both crashed the process
during development. Mitigations: `KMP_DUPLICATE_LIB_OK=TRUE` (set in `bankrag/__init__.py` on macOS),
importing torch before faiss, and running faiss single-threaded (exact single-query search takes a few ms
anyway). Because OpenMP warns that duplicate runtimes can produce wrong results, a unit test and the
retrieval-evaluation script compare FAISS rankings with an exact NumPy computation.
