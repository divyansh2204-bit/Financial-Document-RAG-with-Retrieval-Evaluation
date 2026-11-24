# PROGRESS

Resumable log for building the Bank Annual Report RAG system (spec: `docs/spec.md`, section 16 overrides).

## Phase plan

| # | Phase | Status |
|---|-------|--------|
| 0 | Setup: git, .gitignore, venv (py3.12), requirements, package skeleton, config/.env | done |
| 1 | Corpus validation → `data/metadata/manifest.csv`, `VALIDATION_REPORT.md` | done (20/20 pass, 10,394 pages) |
| 2 | Ingestion: page-wise extraction, header cleaning, table rows, ₹ glyph normalisation, flags | done |
| 3 | Chunking: per-model tokenizer, 250/500/1000 tokens, 15% overlap, JSONL export | done |
| 4 | Embeddings + FAISS (MiniLM, MPNet; MPS), cache, stats → `results/index_stats.csv` | MiniLM done; MPNet building |
| 5 | RAG pipeline + `answer()` + Ollama + citations + number checks; BM25/hybrid modes | done |
| 6 | Streamlit app (`app/streamlit_app.py`) | done (not yet launched in browser) |
| 7 | Benchmark: 20 questions, 35 gold evidence items validated verbatim | done |
| 8 | Retrieval evaluation | MiniLM preview done; full run after MPNet |
| 9 | Answer evaluation (deterministic + disclosed LLM judge) | pending |
| 10 | Tests (67 passing) | done |
| 11 | Documentation | pending |
| 12 | Leak check, private GitHub repo, push | pending |

## Log

- Phases 0-2 committed. Rupee glyph normalisation needed two iterations (SBI uses "H"/"C" + "Crore", Kotak "H ").
- macOS: torch and faiss-cpu wheels both bundle libomp → crashes. Fix: `KMP_DUPLICATE_LIB_OK=TRUE` (bankrag/__init__.py),
  torch imported before faiss, faiss single-threaded; FAISS results checked against NumPy brute force (test + eval script).
- Bug found by tests: "FY2025-26" was not parsed by the query filter (`\b` between FY and digits); fixed.
- MiniLM dense retrieval preview: passage Hit@5 0.29–0.41 with filters; doc-level coverage ~0.97 → added BM25 + hybrid.

### Next
1. Wait for `scripts/build_indexes.py` (log: logs/build_indexes.log) to finish MPNet.
2. `python scripts/build_benchmark.py && python scripts/run_retrieval_eval.py && python scripts/make_plots.py`
3. Answer eval: `python scripts/run_answer_eval.py --configs <best>... --judge`
4. Docs, leak check, push.
