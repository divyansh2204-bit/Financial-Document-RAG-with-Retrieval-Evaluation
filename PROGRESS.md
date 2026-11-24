# PROGRESS

Resumable log for building the Bank Annual Report RAG system (spec: `docs/spec.md`, section 16 overrides).

## Phase plan

| # | Phase | Status |
|---|-------|--------|
| 0 | Setup: git, .gitignore, venv (py3.12), requirements, package skeleton, config/.env | in progress |
| 1 | Corpus validation: open each PDF, confirm bank/year/doc type, page count, sha256, empty-text pages → `data/metadata/manifest.csv` + validation report | pending |
| 2 | Ingestion: page-wise extraction, header/footer cleaning, table/extraction-problem flags | pending |
| 3 | Chunking: token-based (per-model tokenizer), 256/500/1000 tokens, overlap, stable IDs, JSONL export, embedded-fraction stats | pending |
| 4 | Embeddings + FAISS (MiniLM, MPNet; MPS), disk cache, indexing time/memory | pending |
| 5 | RAG pipeline: retrieval, context assembly, Ollama client, grounded prompt, citations, `answer(question)` | pending |
| 6 | Streamlit app | pending |
| 7 | Benchmark: 20 questions from extracted text (all marked NEEDS HUMAN VERIFICATION), gold chunks from gold pages | pending |
| 8 | Retrieval evaluation: Hit@K, MRR, latency for k∈{3,5,10} × 3 chunk sizes × 2 models; plots | pending |
| 9 | Answer evaluation: deterministic checks + (disclosed) LLM judge | pending |
| 10 | Tests (pytest, synthetic demo corpus, mocked LLM) | pending |
| 11 | Documentation (README + 5 docs) | pending |
| 12 | Leak check, create private GitHub repo `bank-annual-report-rag`, push | pending |

## Log
