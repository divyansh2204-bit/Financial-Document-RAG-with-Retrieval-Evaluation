# Interview preparation

Questions an interviewer might ask about this project, with answers tied to what was actually built and
measured. Numbers refer to `results/` and `docs/IMPLEMENTATION_REPORT.md`.

---

### 1. What is RAG and why use it for annual reports instead of asking an LLM directly?
RAG retrieves relevant passages from a document collection and asks the LLM to answer from them. For financial
figures, a model's parametric memory is unreliable and unverifiable; RAG gives answers tied to a specific
document and page, works on documents published after the model's training cut-off (FY2025-26 reports), and
makes "not in the documents" a detectable state.

### 2. Walk me through the pipeline.
PDF → page text (PyMuPDF, table rows rebuilt, ₹ normalised, headers removed) → token chunks with metadata →
sentence embeddings (L2-normalised) → FAISS `IndexFlatIP` → at query time: parse bank/FY filter, embed question,
search top-k → build numbered sources → `qwen2.5:7b` via Ollama with grounding rules → parse citations →
verify numbers against cited passages → answer + citations + passages.

### 3. Why did you measure chunk size in tokens of the embedding model's tokenizer?
Because "size" only matters relative to what the model reads. Characters ≠ tokens (≈ 4 characters per token in
English, fewer for numbers), and MiniLM's and MPNet's tokenizers differ. Using each model's tokenizer also
lets me compute exactly how much of each chunk is embedded.

### 4. What happens when a chunk is longer than the embedding model's limit?
Sentence-Transformers truncates silently. MiniLM embeds 254 content tokens, MPNet 382. A 1,000-token chunk
is ~25 % embedded by MiniLM and ~38 % by MPNet; a 500-token chunk ~51 % / ~76 %. The unembedded tail can't help
retrieval, but it is still passed to the LLM. I added a 250-token control that fits fully in both models to
separate "chunk too big for the encoder" from "chunk granularity".

### 5. Why cosine similarity and why normalise?
Sentence-Transformers models are trained with cosine objectives, so cosine is the natural measure. With unit
vectors cosine = dot product, so FAISS's inner-product index gives exact cosine scores. Without normalisation,
inner product would favour long vectors. `build_index` raises if vectors aren't unit length.

### 6. Why `IndexFlatIP` and not HNSW or IVF?
At most 32,325 vectors per index. Exact search takes milliseconds, so approximation adds recall loss and tuning
for no benefit. I'd switch to HNSW/IVF-PQ at millions of chunks or under tight memory limits.

### 7. How do you keep source metadata from being lost?
Provenance is attached at the page level and carried through chunking. Chunks store doc_id, filename, bank, FY
and the list of pages they touch. Texts are sliced via tokenizer offsets, never decoded. The index stores a
chunk-id list and refuses to load if the order doesn't match the chunk file. Citations are reconstructed from
the chunk, not from the LLM's text.

### 8. How did you create the evaluation benchmark without inventing gold answers?
I searched the extracted text for facts and took gold answers from the page text. I stored the exact document,
PDF page, a verbatim evidence quote and a short anchor. A script checks that every quote occurs on its stated
page (38/38 pass). Every gold answer is marked "NEEDS HUMAN VERIFICATION" for the owner to check against the
PDF. Unsupported questions were checked with text searches (e.g. no senior-citizen FD rate in HDFC's FY2026
report).

### 9. How are relevant chunks determined?
Only from gold evidence: a chunk is relevant (passage level) if it is from the gold document, covers the gold
page and contains the anchor string. A lenient page-level label drops the anchor condition. Never from what
the retriever returned. Otherwise the benchmark would measure agreement with itself.

### 10. Explain Hit Rate@K and MRR, and why not NDCG.
Hit@K is the share of questions with ≥ 1 relevant chunk in the top K. MRR is the mean of 1/rank of the first
relevant chunk, so it rewards putting it first. NDCG needs graded relevance (highly vs partly relevant); my
labels are binary and most questions have one or a few relevant chunks, so NDCG would add little beyond MRR.

### 11. What did the experiments show?
Measured on 17 answerable questions (passage-level Hit@5, metadata filters on):
(a) **Filtering by bank/FY is the biggest single lever.** Without filters, dense MiniLM Hit@5 is 0.06–0.18;
with filters, 0.29–0.41. The right *document* is found almost always (doc coverage ≈ 1.0 with filters), but
the right *page* often isn't.
(b) **The best BM25 configuration beats the best dense configuration at every k** (Hit@3 0.71 vs 0.53, Hit@5
0.76 vs 0.65, Hit@10 0.82 vs 0.65), with sub-millisecond search and no embedding cost.
(c) **MPNet beats MiniLM** at 500 and 1,000 tokens (Hit@5 0.47 vs 0.29, 0.65 vs 0.35) and ties at 250 (0.41).
At Hit@10 and MRR, MPNet is ahead at all sizes.
(d) **The chunk-size effect depends on the model.** MiniLM is best at 250 tokens. MPNet is best at 1,000
(0.65 vs 0.41 at 250), even though only 38 % of a 1,000-token chunk is embedded. Larger chunks cover more
pages, so the gold page is more likely to sit inside a retrieved chunk.
(e) **For end-to-end answers**, MPNet/1,000/dense/top-5 had the highest deterministic factual correctness
(14/17). BM25 and hybrid reached 12/17. MiniLM/250 reached 7/17, mostly because it abstained on 8 answerable
questions. All configurations abstained on all 3 unsupported questions.
With 17 questions, differences of one or two questions (0.06–0.12) are within noise.

### 12. Why might BM25 outperform sentence embeddings here?
The questions contain rare, exact terms ("CASA ratio", "capital adequacy", "Citibank") that BM25 rewards via
IDF. General-purpose sentence encoders (trained on web and Q&A pairs) compress a 250-token chunk of dense
financial prose or a table into one vector, and similar boilerplate repeats across 20 reports. Number-heavy
table text is especially poorly represented in such embeddings.

### 13. What is hybrid retrieval and how did you implement it?
Combine dense and lexical rankings. I used Reciprocal Rank Fusion: each method returns its top 50 and each chunk
scores Σ 1/(60 + rank). RRF needs no score calibration between cosine and BM25. Hybrid can underperform the
better single method when the other is much weaker; that's a measured result here, not an assumption.

### 14. How do you prevent hallucinated numbers?
Four layers. (1) The prompt allows only the sources and requires copying figures with their units. (2) There is
an explicit abstention token. (3) After generation, every number in the answer is checked for a verbatim
occurrence (digit-grouping-insensitive) in the cited passages and in all retrieved passages. (4) The UI shows
unverified numbers as unverified, and flags answers without valid citations. Computed values, like a unit
conversion, are therefore visibly marked. This catches figures that are absent, not figures that are present but
attached to the wrong year or line item. That case needs the citation-page check and human review.

### 15. How does the system handle unsupported questions?
It handles them at two levels. Deterministically: if the question names a bank/FY with no report in the corpus
(e.g. SBI FY2027), retrieval returns nothing and the pipeline abstains without calling the LLM. Generatively:
otherwise the LLM must emit `INSUFFICIENT_EVIDENCE:` when the sources don't contain the answer (e.g. Bank of
Baroda's profit, where only incidental mentions exist). The evaluation reports correct abstention and
over-abstention separately.

### 16. Why are units such a problem in this corpus?
ICICI reports in ₹ billion (and ₹ '000s in statements). Others use ₹ crore in narrative and ₹ thousands or crore
in statements. SBI's statements use "(000s omitted)" with figures like 5975642,12,27. An answer of "17,946" is
meaningless without a unit, and a silent conversion can be off by 100× (1 billion = 100 crore). The prompt forbids
silent conversion and the answer evaluation checks the unit.

### 17. Standalone vs consolidated — how do you handle it?
Bank results exist on a standalone (bank only) and consolidated (with subsidiaries) basis. ICICI's FY2026
standalone PAT is ₹501.47 billion vs ₹542.08 billion consolidated. Page headers such as "STANDALONE FINANCIAL
STATEMENTS" are deliberately not stripped. A per-page basis hint goes into the source header, and the prompt
requires stating the basis.

### 18. How did you deal with tables?
Pages with ≥ 15 % numeric words are rebuilt row-wise from word coordinates, with " | " for large horizontal gaps.
It isn't true table structure recognition: multi-line labels, merged headers and mixed layouts can still break.
Those pages are flagged and the model is told columns may be misaligned. An improvement would be a
table-structure model (e.g. PyMuPDF `find_tables`, Camelot, or a layout model) storing tables as structured
rows with their column headers.

### 19. How do you evaluate answers, and why not just use an LLM judge?
Deterministic checks come first: numbers, units, citation page match, abstention, and unsupported numbers.
They're transparent and reproducible. An LLM judge (qwen2.5:7b here) is reported separately and disclosed. It
grades output from a model of the same family, it is sensitive to wording, and a 7B judge makes mistakes.
Retrieval and answer quality are reported separately so a failure can be attributed.

### 20. What were the main engineering issues?
* ₹ glyph substitutions differing per report (`` ` ``, `H`, `C`, `J`), found by inspecting the extracted text.
* The year filter didn't recognise "FY2025-26": `\b` doesn't match between "FY" and "2025". A unit test caught it.
* torch and faiss-cpu wheels on macOS each bundle `libomp`, which caused aborts and segfaults. Fixed by import
  order, `KMP_DUPLICATE_LIB_OK`, and single-threaded faiss, plus a FAISS-vs-NumPy equality check.
* Caching embeddings by a content fingerprint, so changing extraction invalidated stale embeddings.

### 21. How would you scale this to thousands of reports?
Store the index (HNSW or IVF-PQ) and chunk store in a vector database with metadata filtering on bank/year/
section. Batch-embed on GPU, embed incrementally by document hash, and keep a BM25/sparse index (e.g. OpenSearch,
SPLADE) for hybrid. Add a cross-encoder re-ranker on the top 50, and precompute structured tables for numeric
questions.

### 22. What would you improve first?
(1) A cross-encoder re-ranker over the top 50 from hybrid retrieval. (2) Structured table extraction with column
headers. (3) Section-aware chunking (statements, notes, MD&A) with section metadata. (4) A finance-tuned or
larger embedding model (e.g. bge/e5 families with longer inputs). (5) A larger, human-verified benchmark,
since 17 answerable questions give wide confidence intervals.

### 23. How confident are you in the evaluation numbers?
Moderately. With 17 answerable questions, one question changes Hit@K by ~0.06, so small differences are noise.
Gold answers are drafted from extracted text and still need the owner's verification. Latency is from one
laptop (Apple MPS) with other processes running. The direction of large effects (filters, BM25 vs dense) is
more trustworthy than exact values.

### 24. How would the planned QLoRA fine-tuning reuse this?
It reuses the chunk JSONL (text plus provenance) to build training examples and `answer()` as the baseline and
evaluation harness. Any fine-tuned model served through Ollama plugs into `RAGPipeline` as an `LLMClient`, and
the same benchmark and deterministic scorers measure whether fine-tuning improves citation and unit fidelity
or only fluency.

### 25. What is the difference between a bi-encoder and a cross-encoder?
A bi-encoder embeds query and passage separately, so passages are pre-computed and search is fast. A
cross-encoder reads query and passage together and outputs a relevance score. It is more accurate but needs one
forward pass per pair, so it is used to re-rank a short candidate list.
