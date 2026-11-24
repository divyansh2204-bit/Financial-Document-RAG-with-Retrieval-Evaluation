# CLAUDE CODE TASK: BUILD A COMPLETE FINANCIAL DOCUMENT RAG SYSTEM

You are an autonomous senior NLP engineer, AI researcher, Python developer, and software quality engineer.

Build a complete, reproducible, GitHub-ready Retrieval-Augmented Generation project from scratch.

**Project name:** Financial Document RAG with Retrieval Evaluation

**Repository folder:** `financial-document-rag`

Work inside the current VS Code workspace.

Do not stop after planning. Implement the complete system, run tests, conduct feasible experiments, and prepare documentation.

Use free/open-source tools wherever possible.

## 1. Objective

Build a system that answers financial questions using information retrieved from company annual reports and financial filings.

The system must provide source references and avoid unsupported answers.

The project must demonstrate:

- PDF processing
- Text chunking
- Embedding generation
- Vector retrieval
- Retrieval evaluation
- Context-grounded answer generation
- Source attribution
- Systematic experimental comparison

## 2. Technology stack

Use:

- Python
- PyMuPDF
- Pandas
- NumPy
- Sentence Transformers
- FAISS
- Hugging Face
- A suitable local LLM through Ollama or equivalent
- Streamlit
- Plotly where appropriate
- Pytest

Do not require a paid API.

Make embedding models and generation models configurable.

## 3. Financial document dataset

Target approximately 30–50 publicly available financial PDFs.

Prefer official annual reports or regulatory filings from a coherent set of companies.

Implement a downloader only for publicly accessible, permitted documents.

Do not bypass authentication, paywalls, access controls, or website restrictions.

Store document metadata:

- Company
- Financial year
- Document type
- Source URL
- Filename
- Page number
- Document identifier

If 30–50 documents cannot be downloaded, use the available verified documents and report the actual corpus size.

Provide a small, clearly labelled demonstration corpus for testing.

Do not fabricate annual reports or financial figures and present them as authentic filings.

## 4. Document processing

Implement:

1. PDF ingestion.
2. Page-by-page text extraction.
3. Cleaning of repeated headers and irrelevant formatting where appropriate.
4. Detection or reporting of extraction problems.
5. Chunk generation.
6. Metadata preservation.
7. Embedding generation.
8. FAISS indexing.

Financial tables require special care.

Do not silently assume that extracted tables preserve the correct row-column relationships.

Record extraction limitations.

## 5. Chunking experiments

Implement configurable token-based chunking.

Compare:

- 500-token chunks
- 1,000-token chunks

Use a documented overlap strategy.

Store stable chunk IDs and page references.

Ensure chunk size is measured in tokens rather than accidentally mixing characters and tokens.

## 6. Embedding models

Compare at least:

- A suitable MiniLM sentence embedding model.
- A suitable MPNet sentence embedding model.

Use cosine similarity or another justified retrieval measure.

Ensure embeddings are normalised when required by the selected FAISS similarity implementation.

Record model dimensions, indexing time, retrieval latency, and memory requirements where measurable.

## 7. RAG pipeline

Implement:

User question → Query embedding → FAISS retrieval → Context assembly → Local LLM → Grounded answer → Source citations.

The model must receive instructions to use retrieved evidence and abstain when information is missing.

Display the document title and page number for cited passages.

Prevent source metadata from being lost during chunking.

## 8. Streamlit application

Build an interface containing:

- Question input
- Answer display
- Source references
- Retrieved passage viewer
- Similarity scores where meaningful
- Model configuration
- Retrieval settings
- Clear errors and unsupported-answer messages

Do not display unsupported numerical claims as verified facts.

## 9. Evaluation dataset

Create a benchmark of 20 manually verified financial questions.

Each question must contain:

- Question
- Expected answer
- Relevant document
- Relevant page or passage
- Relevant chunk identifiers, where applicable
- Question type

Do not invent gold answers.

If a complete verified benchmark cannot be created from available documents, implement the evaluation framework, create only verified examples, and report the incomplete coverage.

Include questions requiring direct retrieval, comparisons, numerical interpretation, and unsupported-question handling.

## 10. Retrieval evaluation

Implement metrics directly in Python:

- Hit Rate@K
- Mean Reciprocal Rank
- Retrieval latency

Evaluate top-k values of 3, 5, and 10.

Compare both chunk sizes and embedding models using consistent benchmark questions.

Use NDCG only if meaningful relevance labels are available.

## 11. Answer evaluation

Evaluate:

- Factual correctness
- Numerical correctness
- Citation support
- Unsupported claims
- Appropriate abstention

Use transparent scoring criteria.

Distinguish retrieval performance from final answer quality.

## 12. Experiments

Create an experiment runner that can compare:

- Chunk size
- Embedding model
- Top-k
- Answer generation settings

Save results as CSV or JSON.

Generate plots comparing configurations using actual measured results.

Do not fabricate improvements.

## 13. Testing

Implement tests for:

- PDF ingestion
- Chunk generation
- Metadata preservation
- Embedding dimensions
- FAISS indexing
- Retrieval
- Citation formatting
- Metric calculations
- Unsupported-question handling

Mock local LLM calls when necessary.

## 14. Documentation

Create:

- `README.md`
- `docs/ARCHITECTURE.md`
- `docs/PROJECT_EXPLANATION.md`
- `docs/EVALUATION_METHODOLOGY.md`
- `docs/INTERVIEW_PREPARATION.md`
- `docs/IMPLEMENTATION_REPORT.md`

The project explanation should teach the entire RAG pipeline from first principles.

Include at least 20 relevant technical interview questions.

## 15. Completion criteria

The project must have a functioning ingestion pipeline, FAISS retrieval, answer generation interface, evaluation scripts, and tests.

Run actual retrieval experiments if the documents and models are available.

If local generation is unavailable, test retrieval independently and document how to enable generation.

Provide exact installation and execution commands.

Finish the implementation autonomously and report what was genuinely verified.

Begin now.

## 16. Environment and data specifics (added by project owner)

This section overrides any conflicting instruction in sections 1–15.

### Environment
- macOS (Apple Silicon, 16 GB RAM). Create the virtual environment in `.venv`
  with Python 3.12 (`python3.12 -m venv .venv`), NOT the system default Python 3.15.
- Do NOT use, create, or modify anything in PostgreSQL (other projects use it).
- Ollama is installed and running (http://localhost:11434). Use `qwen2.5:7b` as the
  default generation model; make it configurable via `.env`.
- Embedding models: `sentence-transformers/all-MiniLM-L6-v2` and
  `sentence-transformers/all-mpnet-base-v2` (public Hugging Face downloads are
  allowed). Use Apple MPS if available, otherwise CPU. Use `faiss-cpu`.
- The workspace already contains `docs/spec.md` and `data/raw/`. Do not delete or
  modify these. Build the project around them.

### Corpus (already downloaded — do NOT download anything)
- 20 annual reports in `data/raw/`: 5 Indian banks × 4 financial years.
  Banks: State Bank of India (`sbi`), HDFC Bank (`hdfc`), ICICI Bank (`icici`),
  Axis Bank (`axis`), Kotak Mahindra Bank (`kotak`).
  Filenames: `<bank>_fy<YYYY>.pdf`, e.g. `sbi_fy2026.pdf`. FY2026 means the
  financial year April 2025 – March 2026 (the "Annual Report 2025-26").
- They were downloaded manually: the copies filed with BSE (via screener.in
  document links) or the banks' investor-relations pages.
- The corpus is DELIBERATELY scoped to 20 documents by the project owner. This
  replaces the 30–50 target; report it as a scoping decision, not a failure.
- Do not implement or run any downloader. Instead create `data/metadata/manifest.csv`
  (company, financial_year, document_type, filename, page_count, sha256,
  source_url). Leave source_url as "TO BE FILLED BY OWNER" — never invent URLs.
- First, validate every PDF: open it, confirm from the first pages that it is the
  annual report of the stated bank for the stated year, record page count, and flag
  anything that looks partial, a different document type, or mismatched. Detect
  pages with no extractable text and report them.
- The demonstration corpus for tests must be tiny and clearly synthetic.

### Technical requirements
- Embedding input limit: all-MiniLM-L6-v2 reads at most 256 word-piece tokens and
  all-mpnet-base-v2 at most 384; longer text is silently truncated. 500- and
  1,000-token chunks therefore exceed both limits. Keep the 500 vs 1,000
  comparison as required, but: measure chunk length with each embedding model's
  own tokenizer, report what fraction of each chunk is actually embedded, and add
  a third chunk size that fits within the limit (e.g. 256 tokens) as a control.
  Explain the effect clearly in EVALUATION_METHODOLOGY.md.
- Compute: ~20 reports of several hundred pages each × 3 chunk sizes × 2 models.
  Cache embeddings and indexes to disk (git-ignored) so nothing is recomputed
  unnecessarily. Record indexing time and memory. Do not silently subsample; if
  something must be reduced, say exactly what and why.
- Units: banks report in different units (e.g. ICICI often in ₹ billion, others in
  ₹ crore). Answers must keep the unit stated in the source and say whether a
  figure is standalone or consolidated when the source distinguishes them.
- Provide a stable, documented interface that a later project (QLoRA fine-tuning
  on the same corpus) can reuse: chunk export as JSONL with full metadata and a
  Python function `answer(question) -> {answer, citations, retrieved_chunks}`.

### Honesty rules for evaluation
- Build the 20-question benchmark from the actual extracted text, with the exact
  document and page for every gold answer, and include unsupported questions.
  Mark every gold answer "NEEDS HUMAN VERIFICATION" — I will check each one
  against the PDF page.
- Determine relevant chunks for each question from the gold page/passage, never
  from the retriever's own output.
- If an LLM is used to judge answers, disclose it, and also report the
  deterministic checks (exact number and unit match, citation page match).
- Never describe anything you wrote as "hand-written", "manually verified", or
  "human-reviewed".

### Workflow rules
- Initialise git at the start. Commit after each completed phase with a clear
  message. At the end, create a NEW PRIVATE GitHub repo named
  `bank-annual-report-rag` with `gh` and push to it.
- NEVER push to, modify, or delete any existing GitHub repository. NEVER use
  `git push --force` or `--force-with-lease`. If the repo name is already taken
  or any push fails, stop, record it in PROGRESS.md, and leave the push to me.
- Never commit the PDFs in `data/raw/`, extracted full text, embeddings, FAISS
  indexes, model files, `.env`, or `.venv/`. Before pushing, run
  `git ls-files | grep -Ei '\.pdf$|\.faiss$|\.npy$|\.index$|(^|/)\.env$|\.venv'`
  and push only if it prints nothing.
- Maintain `PROGRESS.md`: after each phase, record what is done and what is next,
  so a new session can resume if this one stops.
- Screenshots are optional. If capturing them needs system permissions or
  modifying other apps, skip them and say so in the README.