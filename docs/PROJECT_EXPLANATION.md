# Project explanation: RAG over bank annual reports, from first principles

This document explains every step of the system and *why* it is built that way, using examples from this
corpus (20 annual reports of five Indian banks, FY2023–FY2026).

---

## 1. The problem

A language model trained on the internet may "know" that SBI is a large bank, but it does not reliably know
SBI's FY2025-26 standalone net profit, and if asked it may confidently produce a plausible number. For
financial questions that is unacceptable. We want answers that are:

1. **Grounded** – taken from the actual annual report,
2. **Attributable** – every figure points to a document and page a human can open,
3. **Honest** – when the documents do not contain the answer, the system says so.

**Retrieval-Augmented Generation (RAG)** does this by splitting the job in two: a *retriever* finds the
few passages most likely to contain the answer, and a *generator* (an LLM) writes an answer using only those
passages. The LLM acts as a reader, not as a memory.

```
question ─► embed ─► FAISS search ─► top-k passages ─► prompt with rules ─► local LLM ─► answer + [S#] citations
                         ▲                                                              │
                 offline: PDFs ─► pages ─► chunks ─► embeddings ─► index      verify numbers & citations
```

---

## 2. From PDF to text

A PDF stores *glyphs at coordinates*, not paragraphs. PyMuPDF (`pymupdf`) reads these and reconstructs text.

**Page by page.** We extract each page separately and keep its physical page number. The page is the unit of
provenance: a citation like "sbi_fy2026.pdf, PDF p. 49" lets a reader verify the claim in seconds.

**Things that go wrong, and what we do:**

| Problem | Example in this corpus | Handling |
|---|---|---|
| Tables come out one cell per line | `Deposits` / `3` / `17,946,249,761` / `16,103,480,210` on four lines | Numeric pages are rebuilt row-wise from word coordinates: `Deposits \| 3 \| 17,946,249,761 \| 16,103,480,210` |
| Custom rupee font | ₹ extracted as `` ` `` or `H` ("H61,077 Crore") | Narrow regex rules map these to ₹ only next to amounts/units |
| Running headers/footers | "146 \| Annual Report 2025-26" on every page | Repeated edge lines removed (but "STANDALONE FINANCIAL STATEMENTS" kept) |
| Image-only pages | photos, infographics | Detected and reported (`VALIDATION_REPORT.md`); no OCR is done |
| Cover letters | each BSE filing starts with a letter to the exchange | Detected; kept (harmless) and noted |

**Why care about tables?** Most financial facts live in tables. If "Deposits" and its two numbers are
separated, neither the retriever nor the LLM can tell which number is which year. Even after row
reconstruction, the *column header* ("31.03.2026" vs "31.03.2025") may be several lines above the number.
That is why the prompt warns the model about column alignment and why we never treat extracted tables as
perfectly structured data.

**Units are a trap.** The same quantity appears as:
* ICICI: "Total Deposits ₹17,946.25 billion" and, in the balance sheet, "17,946,249,761" with "₹ in '000s";
* SBI: "5975642,12,27" under "(000s omitted)" — Indian-style grouping of a figure in ₹ thousands
  (≈ ₹59.76 lakh crore = ₹59.8 trillion);
* HDFC/Kotak/Axis/SBI narrative sections: "₹ crore" with Indian grouping (₹27,14,715 crore).

The pipeline therefore copies units exactly from the source and never silently converts.

---

## 3. Chunking

Retrieval works on pieces of text ("chunks"), not whole 500-page reports, because (a) the LLM can only read a
limited context and (b) an embedding of an entire report would average away every specific fact.

**Tokens, not characters.** Models read *tokens* (word pieces). "Kotak" may be one token, "₹14,007.70" several.
Chunk size is measured with the *same tokenizer as the embedding model*, so "500 tokens" means 500 tokens to that
model. (Mixing characters and tokens is a classic bug: 500 characters ≈ 100–130 tokens.)

**Sliding window with overlap.** With size 500 and overlap 75, chunk 1 is tokens 0–499, chunk 2 is 425–924, and
so on. Overlap ensures that a sentence cut at a boundary appears whole in at least one chunk. We use 15 % of the
chunk size.

**Offsets, not decoding.** We keep each token's character offsets and slice the *original* text. Decoding token
ids back to text would lowercase it (the MiniLM tokenizer is uncased) and lose "₹".

**Metadata travels with each chunk**: bank, FY, filename, the list of pages it covers, a stable id
(`sbi_fy2026|minilm|c500|00123`), whether it came from a table-like page, detected units and the
standalone/consolidated hint.

---

## 4. Embeddings

An **embedding model** maps text to a vector (MiniLM: 384 numbers; MPNet: 768) such that texts with similar
meaning get nearby vectors. These are *bi-encoders*: the question and each chunk are embedded independently,
so chunk vectors can be computed once, offline.

* `all-MiniLM-L6-v2`: 6 layers, 22.7M parameters, fast; reads at most **256** tokens.
* `all-mpnet-base-v2`: 12 layers, ~109M parameters, usually more accurate; reads at most **384** tokens.

**The truncation trap.** Anything beyond the input limit is silently cut off. A 1,000-token chunk embedded with
MiniLM is represented only by its first 254 content tokens – about a quarter of it. The rest is still *given to the
LLM* if the chunk is retrieved, but it cannot help the chunk *get* retrieved. That is why this project measures
the embedded fraction and adds a 250-token control (see `EVALUATION_METHODOLOGY.md`).

**Cosine similarity** measures the angle between vectors: cos = (a·b)/(|a||b|). If every vector is scaled to
length 1 (L2-normalised), cosine equals the plain dot product, which is what FAISS's `IndexFlatIP` computes.
Normalisation is therefore required, and `build_index` refuses non-normalised vectors.

---

## 5. Vector search with FAISS

FAISS stores the matrix of chunk vectors and returns the top-k by inner product. `IndexFlatIP` is **exact**
(brute force): for 32,325 vectors of 384 or 768 floats this takes milliseconds, so approximate indexes (IVF, HNSW)
would add error for no benefit. Index sizes: number of chunks × dimension × 4 bytes (e.g. 32,325 × 384 × 4 bytes ≈ 47 MB for MiniLM with 250-token chunks).

**Metadata filtering.** Twenty reports from five similar banks use near-identical vocabulary. "What was the net
interest margin?" matches NIM tables in all twenty. When a question names a bank and/or year ("Axis Bank …
FY2025-26"), a deterministic parser restricts the search to those documents (`faiss.IDSelectorBatch`). If the
question names a report that is not in the corpus (FY2027), the system abstains immediately.

**Lexical and hybrid retrieval.** BM25 scores chunks by exact term overlap, weighted by rarity (IDF) and
normalised by length. It is strong for exact terms and numbers ("CASA ratio", "Schedule 3"). Hybrid retrieval
combines dense and BM25 rankings with **Reciprocal Rank Fusion**: score = Σ 1/(60 + rank). These are measured
as extra experiments.

---

## 6. Generation with a local LLM

The default generator is `qwen2.5:7b` served by **Ollama** on the laptop (no paid API, no data leaves the
machine). The prompt contains:

1. A **system prompt** with rules: use only the numbered sources; cite [S#] after each claim; copy figures and
   units exactly; state standalone vs consolidated; do not guess misaligned table columns; if unsupported,
   reply `INSUFFICIENT_EVIDENCE:` and say what is missing.
2. The **sources**, each with a header such as
   `[S2] ICICI Bank — Annual Report 2025-26 (file icici_fy2026.pdf, PDF p. 247) (units mentioned on page: thousand; page header says: standalone; machine-extracted table)`.
3. The **question**.

Temperature is 0 (deterministic, no creativity needed) and a fixed seed is set.

**After generation we do not simply trust the answer.** The pipeline:
* parses `[S#]` markers and maps them back to chunk ids, documents and pages;
* rejects citations of non-existent sources;
* extracts every number in the answer and checks whether it appears verbatim (ignoring digit grouping) in the
  cited passages and in any retrieved passage. Figures that do not appear are shown as *not verified* in the
  UI. They may be legitimate calculations (e.g. a unit conversion) but are never presented as verified facts.

---

## 7. Evaluation: separate the retriever from the generator

A wrong answer can come from two places: the right passage was never retrieved, or it was retrieved and the
LLM misread it. We therefore measure them separately.

**Retrieval** (no LLM involved): for each benchmark question we know, from the PDF text, which page holds the
answer. A chunk is *relevant* if it covers that page and contains the gold anchor text. Then:
* **Hit Rate@K** — fraction of questions with at least one relevant chunk in the top K;
* **MRR** — mean of 1/rank of the first relevant chunk (rewards ranking it first);
* **latency** — query embedding + search time.

**Answers**: deterministic checks (are the gold numbers present? the unit? does a citation point to a gold
page? did it abstain on unanswerable questions, or wrongly on answerable ones? are there numbers that appear in
no retrieved passage?), plus an optional LLM judge which is disclosed as such because a 7B model grading its own
family's output is a weak signal.

---

## 8. What this project shows (see `IMPLEMENTATION_REPORT.md` for numbers)

* A complete, reproducible pipeline over a real corpus of 10,394 pages.
* How chunk size interacts with the embedding model's input limit.
* That for this kind of corpus, exact-term matching (BM25) and metadata filtering matter at least as much as
  the choice of sentence-embedding model.
* That grounded generation needs *checks after generation*, not only instructions before it.
