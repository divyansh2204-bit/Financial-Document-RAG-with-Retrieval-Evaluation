# Evaluation methodology

This document explains how every reported number is produced and what it can and cannot support.
Retrieval quality and answer quality are measured **separately**.

## 1. Benchmark (`data/benchmark/questions.json`)

* 20 questions over the real corpus: 8 direct retrieval, 6 comparison (year-on-year or across banks),
  3 numerical interpretation (units, unit conversion, standalone vs consolidated), 3 unsupported.
* **Provenance of gold answers.** Gold answers were drafted by the AI coding assistant by searching the text
  extracted from the PDFs. Each answerable question lists one or more `gold_evidence` items: `doc_id`, 1-based
  physical PDF page, a verbatim `evidence_quote` and a short `anchor`. `scripts/build_benchmark.py` checks
  that every quote and anchor occurs on the stated page of the extracted text (38/38 items pass in benchmark v2;
  `data/benchmark/evidence_validation.json`).
* **Status.** Every question is marked `"verification_status": "NEEDS HUMAN VERIFICATION"`. The extracted-text
  check proves the text exists on that page. It does not prove that the extraction is faithful (e.g. table
  columns) or that the gold answer interprets it correctly. The project owner will check each item against
  the PDF page.
* **Revision v1 → v2.** After the first answer run, three gold answers (Q03, Q05, Q09) were extended to accept a
  more precise figure that occurs verbatim in the same report (19.71 % vs 19.7 %, 52.83 % vs 52.8 %,
  ₹61,076.62 vs ₹61,077 crore), with the new evidence pages added. Retrieval was re-run with v2 labels. Stored
  answers were re-scored without regeneration (`scripts/rescore_answers.py`), and v1 answer scores are kept in
  `results/answers/*_benchmark_v1.csv`. The same script re-applied the fixed citation parser (see the
  implementation report).
* **Unsupported questions**: a bank not in the corpus (Bank of Baroda, which appears only incidentally), a year
  not in the corpus (SBI FY2027), and a fact absent from the named report (HDFC senior-citizen FD rate). Text
  searches confirming absence are recorded in `evidence_validation.json` (`absence_checks`).
* **Coverage limits.** 17 answerable questions cover 14 of the 20 documents, and 3 unsupported questions are few.
  One question moves Hit@K by 1/17 ≈ 0.059. Differences smaller than about two questions should be treated as
  noise.

## 2. Relevance labels (`data/benchmark/relevant_chunks.json`)

Derived only from gold evidence, never from retriever output, separately for each chunk set
(model × chunk size):

* **passage-level relevant**: chunk is from the gold document, its page list contains the gold page,
  and its whitespace-normalised text contains the anchor (e.g. `₹80,032 crore`).
* **page-level relevant** (lenient): same document and covers the gold page.

A question with several gold pages (e.g. a figure repeated in the highlights, the Directors' Report and the MD&A)
counts as a hit if any of them is retrieved. Q12 needs two documents; `doc_coverage` reports the fraction of
the required documents present in the top K.

## 3. Retrieval metrics (`scripts/run_retrieval_eval.py`, implemented in `bankrag/metrics.py`)

For each configuration and each answerable question the retriever returns the top 10. Metrics at
K ∈ {3, 5, 10} are computed from prefixes of that list (exact search, so the top 3 is the prefix of the top 10).

* **Hit Rate@K** = (1/N) Σ 1[a relevant chunk is in the top K].
* **MRR@K** = (1/N) Σ 1/rank of the first relevant chunk within the top K (0 if none).
* **doc_coverage@K** = fraction of gold documents present among the top-K chunks (diagnostic).
* **Latency**: wall-clock time of query embedding and of the FAISS/BM25 search, each the median of 3 repeats per
  question, after one warm-up query. Hardware: Apple Silicon laptop, 16 GB, embeddings on MPS. Other processes
  (including Ollama) were running, so latencies are indicative only.
* **NDCG is not reported.** Labels are binary and most questions have few relevant chunks, so NDCG would mostly
  restate MRR.
* **Sanity check.** For each index, FAISS top-10 rankings for 5 questions are compared with an exact NumPy cosine
  ranking. The script aborts on any mismatch (guarding the macOS OpenMP workaround).

### Configurations compared
| Factor | Levels |
|---|---|
| Embedding model | `all-MiniLM-L6-v2` (384-d, max 256 tokens), `all-mpnet-base-v2` (768-d, max 384 tokens) |
| Chunk size | 250 (control), 500, 1,000 tokens; overlap 15 % |
| Top-k | 3, 5, 10 |
| Metadata filter | on (restrict to bank/FY named in the question) / off |
| Retrieval method | dense (required experiment), BM25 and hybrid RRF (additional experiments) |

BM25 does not use the embedding model. It is run once per chunk size, on the MiniLM chunk set. MPNet chunk
boundaries differ only marginally because the token counts of the two tokenizers are nearly identical on this
corpus.

## 4. The embedding input limit and what it does to the 500 vs 1,000 comparison

`all-MiniLM-L6-v2` embeds at most 256 word-piece positions and `all-mpnet-base-v2` at most 384, including 2
special tokens. Longer input is **silently truncated**: the vector represents only the first 254 / 382
tokens of the chunk.

| Chunk size | MiniLM tokens embedded | MPNet tokens embedded |
|---|---|---|
| 250 | 250 / 250 = 100 % | 100 % |
| 500 | 254 / 500 ≈ 51 % | 382 / 500 ≈ 76 % |
| 1,000 | 254 / 1,000 ≈ 25 % | 382 / 1,000 ≈ 38 % |

(Measured per chunk with each model's tokenizer; see `results/index_stats.csv`, columns
`share_chunks_truncated` and `corpus_token_share_embedded`.)

Consequences:
1. With 500- or 1,000-token chunks, a fact in the **second half or later** of a chunk has no influence on
   that chunk's vector. The chunk can only be retrieved because of its beginning.
2. The 500 vs 1,000 comparison is therefore not a pure "granularity" comparison. Bigger chunks contain
   more text for the LLM, but their vectors cover a smaller fraction of it. Changing chunk size also changes
   the number of candidates (32,325 vs 16,128 vs 8,068 chunks) and therefore what "top 5" means.
3. The **250-token control** fits fully inside both models. If 250 beats 500/1,000 for dense retrieval, the
   truncated tail is a plausible cause. If 1,000 still wins at the page level, the cause is more likely
   that larger chunks cover more pages.
4. BM25 has no input limit and indexes the full chunk, so it is not affected by truncation. Comparing the
   dense–BM25 gap across chunk sizes is another lens on the truncation effect.
5. Overlap (15 %) slightly reduces the chance that a fact falls in a truncated tail, but does not remove it.

## 5. Answer evaluation (`scripts/run_answer_eval.py`, `bankrag/answer_eval.py`)

Each configuration answers all 20 questions with `qwen2.5:7b` (Ollama, temperature 0, seed 42, context 16,384
tokens). Results store answers, citations and chunk ids, but not passage text.

### Deterministic criteria (primary)
| Criterion | Definition |
|---|---|
| **Numerical correctness** (`number_match`) | every required number group has an alternative present in the answer, comparing digits only (so `27,14,715` = `2714715`; `19.70` = `19.7`) |
| String correctness (`string_match`) | for date questions: an accepted date string appears (case-insensitive) |
| **Factual correctness** (`factual_correct`) | answerable, not abstained, and all number/string groups matched |
| Unit (`unit_match`) | one of the accepted unit words (e.g. `crore`, `billion`, `%`) appears |
| **Citation support** (`citation_page_match`) | at least one cited chunk is from a gold document **and** covers a gold page; `citation_doc_match` relaxes this to document only |
| **Unsupported claims** (`n_unsupported_numbers`) | numbers in the answer (years excluded) that occur in none of the retrieved passages |
| **Appropriate abstention** | for unsupported questions: `correct_abstention` = abstained; for answerable ones `over_abstention` = abstained |

Known weaknesses of these checks: a number can be present but attached to the wrong year or metric (number
match is necessary, not sufficient). Number checks are digit-string matches. A correct conversion (₹17,946.25
billion → ₹17,94,625 crore) shows up as a "number not in passages". Factual correctness for comparison questions
requires both figures, and a one-word conclusion isn't scored separately.

### LLM judge (secondary, disclosed)
With `--judge`, the same local model (`qwen2.5:7b`) grades each answerable question against the reference answer
(correct / partially correct / incorrect / abstained) with a fixed rubric. Limitations: same model family as the
generator (self-preference bias), a small model, and sensitivity to formatting. Judge verdicts are reported
next to, never instead of, the deterministic checks.

### Answer-generation settings compared
Top-k passed to the LLM, retrieval method/model/chunk size and metadata filtering. Each is a full pipeline
configuration listed in `results/answers/summary.csv`. Temperature was kept at 0 throughout (see the
implementation report for what was and wasn't varied).

## 6. Reproducing
```bash
.venv/bin/python scripts/build_benchmark.py        # validate gold evidence, derive relevance labels
.venv/bin/python scripts/run_retrieval_eval.py     # results/retrieval/*
.venv/bin/python scripts/run_answer_eval.py --configs minilm:250:5:on:bm25 --judge
.venv/bin/python scripts/make_plots.py             # results/plots/*
```
