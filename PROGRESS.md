# PROGRESS

Resumable log for building the Bank Annual Report RAG system (spec: `docs/spec.md`, section 16 overrides).

## Phase plan

| # | Phase | Status |
|---|-------|--------|
| 0 | Setup | done |
| 1 | Corpus validation → manifest + validation report | done (20/20 pass, 10,394 pages) |
| 2 | Extraction (tables, ₹ glyphs, headers, flags) | done |
| 3 | Chunking 250/500/1000, per-model tokenizer, JSONL export | done |
| 4 | Embeddings + FAISS for MiniLM & MPNet (6 indexes) | done |
| 5 | RAG pipeline, `answer()`, citations, number checks, BM25/hybrid | done |
| 6 | Streamlit app | done (AppTest smoke test; not viewed in a browser) |
| 7 | Benchmark (20 Q, v2, 38 evidence items verified verbatim; NEEDS HUMAN VERIFICATION) | done |
| 8 | Retrieval evaluation + plots | done |
| 9 | Answer evaluation (6 configs, deterministic + disclosed LLM judge) | done |
| 10 | Tests (70 passing) | done |
| 11 | Documentation | done |
| 12 | Leak check, private GitHub repo, push | done (private: github.com/divyansh2204-bit/Financial-Document-RAG-with-Retrieval-Evaluation) |

## Log

- Phases 0-2 committed. Rupee glyph normalisation needed two iterations (SBI uses "H"/"C" + "Crore", Kotak "H ").
- macOS: torch and faiss-cpu wheels both bundle libomp → crashes. Fix: `KMP_DUPLICATE_LIB_OK=TRUE` (bankrag/__init__.py),
  torch imported before faiss, faiss single-threaded; FAISS results checked against NumPy brute force (test + eval script).
- Bug found by tests: "FY2025-26" was not parsed by the query filter (`\b` between FY and digits); fixed.
- MiniLM dense retrieval preview: passage Hit@5 0.29–0.41 with filters; doc-level coverage ~0.97 → added BM25 + hybrid.

- MPNet indexes built; full retrieval eval (1,530 rows) and answer eval (120 answers, 0 errors) done.
- Benchmark v2 (3 gold answers accept more precise verbatim figures) + citation-parser fix; stored answers
  re-scored without regeneration (scripts/rescore_answers.py). Both disclosed in IMPLEMENTATION_REPORT.md.
- 12 macOS "Python quit unexpectedly" crashes (18:09–18:16) traced to duplicate libomp (torch/faiss/sklearn);
  fixed; no results lost (see IMPLEMENTATION_REPORT.md §10).
- Default config switched to MPNet / 1,000 tokens / dense / top-5 (best measured factual correctness).

### Next
- Owner: verify the 20 gold answers against the PDF pages; fill `source_url` in data/metadata/manifest.csv.
