# Bank Annual Report RAG

Retrieval-Augmented Generation over **20 annual reports of five Indian banks** (SBI, HDFC Bank, ICICI Bank,
Axis Bank, Kotak Mahindra Bank; FY2023–FY2026; 10,394 PDF pages). It answers financial questions with
**source citations (document + PDF page)** and **abstains** when the reports don't contain the answer.
Everything runs locally and for free: PyMuPDF, Sentence-Transformers, FAISS, Ollama (`qwen2.5:7b`), Streamlit.

The project includes a systematic evaluation: 2 embedding models × 3 chunk sizes × top-k ∈ {3, 5, 10} ×
metadata filter on/off, plus BM25 and hybrid retrieval. It uses a 20-question benchmark whose gold answers are
tied to verbatim evidence on specific pages.

> **Status of the benchmark:** every gold answer is marked **NEEDS HUMAN VERIFICATION**. Answers were drafted
> from the extracted text by the AI coding assistant, and the owner checks them against the PDFs.

## Results at a glance (measured; details in [docs/IMPLEMENTATION_REPORT.md](docs/IMPLEMENTATION_REPORT.md))

Retrieval, passage-level Hit Rate@5 on 17 answerable questions, bank/FY metadata filter **on**:

| Method | 250 tokens | 500 tokens | 1,000 tokens |
|---|---|---|---|
| Dense · all-MiniLM-L6-v2 | 0.41 | 0.29 | 0.35 |
| Dense · all-mpnet-base-v2 | 0.41 | 0.47 | 0.65 |
| BM25 (lexical) | 0.71 | **0.76** | 0.71 |
| Hybrid RRF · MPNet | 0.59 | 0.59 | 0.71 |

Without the metadata filter, dense MiniLM drops to 0.06–0.18. One question = 0.059, so small differences are
noise.

### Answer quality

`qwen2.5:7b`, temperature 0, 17 answerable + 3 unsupported questions; deterministic checks:

| Configuration | factually correct | cites a gold page | abstains when it should not | abstains on unsupported |
|---|---|---|---|---|
| MiniLM · 250 tokens · top-5 · dense | 7/17 | 6/17 | 8/17 | 3/3 |
| **MPNet · 1,000 tokens · top-5 · dense** (default) | **14/17** | 9/17 | 2/17 | 3/3 |
| BM25 · 500 tokens · top-5 | 12/17 | 13/17 | 2/17 | 3/3 |
| Hybrid MPNet · 250 tokens · top-5 | 12/17 | 10/17 | 0/17 | 3/3 |

An LLM judge (the same `qwen2.5:7b`; disclosed and secondary) rated 6–12 of 17 answers correct. Full table,
top-k comparison and error analysis: [docs/IMPLEMENTATION_REPORT.md](docs/IMPLEMENTATION_REPORT.md).

![Retrieval methods](results/plots/retrieval_methods_hit5.png)

## Repository layout

```
bankrag/            library: corpus validation, extraction, chunking, embeddings, FAISS index, BM25,
                    query filters, retrieval, prompting, Ollama client, citations, pipeline, metrics, eval
app/                Streamlit UI
scripts/            validate_corpus, extract_corpus, build_indexes, build_benchmark,
                    run_retrieval_eval, run_answer_eval, make_plots
tests/              pytest suite (synthetic demo corpus, mocked LLM)
data/raw/           the 20 PDFs (owner-supplied; NOT committed)
data/metadata/      manifest.csv (+ validation report)
data/benchmark/     questions.json, evidence_validation.json, relevant_chunks.json
data/processed/     extracted pages + chunk JSONL (generated; NOT committed)
data/cache/         embeddings + FAISS indexes (generated; NOT committed)
results/            index stats, retrieval + answer evaluation CSV/JSON, plots
docs/               architecture, explanation, methodology, interview prep, implementation report, spec
```

## Installation (macOS, Apple Silicon; tested)

```bash
cd Financial-Document-RAG-with-Retrieval-Evaluation
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt          # or: -r requirements-lock.txt for exact versions
.venv/bin/pip install -e .
cp .env.example .env                               # adjust models / settings if needed

# Local LLM (free): install Ollama from https://ollama.com, then
ollama pull qwen2.5:7b
ollama serve                                       # if not already running (http://localhost:11434)
```

Embedding models (`sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`) download
from Hugging Face on first use. Apple MPS is used when available, otherwise CPU (`EMBEDDING_DEVICE` in `.env`).

## Running the pipeline

Put the 20 PDFs in `data/raw/` as `<bank>_fy<YYYY>.pdf` (e.g. `sbi_fy2026.pdf`; FY2026 = April 2025–March 2026).
Nothing is downloaded by this project.

```bash
.venv/bin/python scripts/validate_corpus.py    # manifest.csv + VALIDATION_REPORT.md (≈1 min)
.venv/bin/python scripts/extract_corpus.py     # data/processed/pages.jsonl (≈20 s)
.venv/bin/python scripts/build_indexes.py      # 6 chunk sets + embeddings + FAISS (MiniLM ≈3 min, MPNet ≈20–35 min on M-series)
#   quicker start: .venv/bin/python scripts/build_indexes.py --models minilm --sizes 250
.venv/bin/python scripts/build_benchmark.py    # validate gold evidence, derive relevance labels
.venv/bin/python scripts/run_retrieval_eval.py # results/retrieval/
.venv/bin/python scripts/run_answer_eval.py --judge \
    --configs minilm:250:5:on:dense mpnet:1000:5:on:dense minilm:500:5:on:bm25   # results/answers/ (needs Ollama)
.venv/bin/python scripts/make_plots.py         # results/plots/
```

### Web app
```bash
.venv/bin/streamlit run app/streamlit_app.py
```
Choose the embedding model, chunk size, top-k, retrieval method (dense / hybrid / BM25), metadata filter, LLM and
temperature. The app shows the answer, cited sources (report + PDF page), each retrieved passage with its score
and flags (e.g. "machine-extracted table"), and a warning for every figure that isn't found verbatim in the
cited passages. Without Ollama it runs in retrieval-only mode. Screenshots are not included: capturing them
would have required screen-recording permissions, so it was skipped.

### Python interface (stable; used by the planned QLoRA project)
```python
from bankrag.pipeline import answer
r = answer("What was State Bank of India's standalone net profit for FY2025-26?")
r["answer"]            # e.g. "State Bank of India's standalone net profit for FY2025-26 was ₹80,032 crore [S5, …]."
r["citations"]         # [{doc_id, filename, page_start, page_end, pages, page_ref, score, label, ...}]
r["retrieved_chunks"]  # [{chunk_id, text, score, rank, doc_id, pages, flags, units, ...}]
```
Defaults come from `.env` (`EMBEDDING_MODEL`, `CHUNK_SIZE`, `TOP_K`, `RETRIEVAL_MODE`, `OLLAMA_MODEL`, …).
Chunk export with full metadata: `data/processed/chunks/<model>_c<size>.jsonl`.

### Tests
```bash
.venv/bin/python -m pytest -q
```
Unit tests use a tiny, clearly **synthetic** demo corpus (`bankrag/demo_corpus.py`, "Demo Bank", every page
labelled "SYNTHETIC TEST DOCUMENT") and a mocked LLM. Two tests marked `corpus` use the real extracted
corpus / index and skip if they're absent.

## Corpus

20 annual reports (5 banks × FY2023–FY2026), supplied by the project owner (BSE filings via screener.in links
or the banks' investor-relations pages). **The corpus was deliberately scoped to 20 documents by the owner**,
in place of the 30–50 suggested in the original specification. `data/metadata/manifest.csv` records company, FY,
document type, page count and SHA-256. `source_url` reads "TO BE FILLED BY OWNER" because URLs were not
invented. Every PDF passed automated validation (bank name, FY label, "annual report", financial statements
present); see `data/metadata/VALIDATION_REPORT.md`. Each file starts with a stock-exchange cover letter. The
Kotak FY2024 file is the full report re-filed under an "Error Clarification" letter.

## Limitations (summary)
* Table extraction is heuristic (row reconstruction from word positions). Column/year alignment can be wrong,
  so table pages are flagged.
* No OCR: 65 pages have no extractable text in the PDFs (90 are empty after header/folio removal, 62 of them image-only). They are reported, not read.
* Benchmark is small (17 answerable + 3 unsupported) and its gold answers await human verification.
* The LLM judge is the same 7B model family as the generator. Deterministic checks are primary.
* See `docs/IMPLEMENTATION_REPORT.md` for the full list and what was and wasn't verified.

## Documentation
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — components and design decisions
* [docs/PROJECT_EXPLANATION.md](docs/PROJECT_EXPLANATION.md) — the RAG pipeline from first principles
* [docs/EVALUATION_METHODOLOGY.md](docs/EVALUATION_METHODOLOGY.md) — benchmark, metrics, truncation effect
* [docs/INTERVIEW_PREPARATION.md](docs/INTERVIEW_PREPARATION.md) — 25 technical interview questions
* [docs/IMPLEMENTATION_REPORT.md](docs/IMPLEMENTATION_REPORT.md) — what was built, measured and verified
* [docs/spec.md](docs/spec.md) — the original task specification
