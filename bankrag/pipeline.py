"""End-to-end RAG: question -> retrieval -> context -> local LLM -> grounded answer with citations.

Stable public interface (also used by the planned QLoRA project):

    from bankrag.pipeline import answer
    result = answer("What was ICICI Bank's standalone net profit in FY2025-26?")
    result["answer"], result["citations"], result["retrieved_chunks"]
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .citations import check_numbers, citation_record, number_checks_as_dicts, parse_citation_ids
from .config import Settings
from .llm import LLMClient, LLMError, OllamaClient
from .prompting import ABSTAIN_TOKEN, SYSTEM_PROMPT, build_context, build_user_prompt
from .retrieval import Retriever

NOT_IN_CORPUS_MSG = (
    "I cannot answer this from the available documents: the question refers to a bank or financial year "
    "whose annual report is not in the corpus."
)


@dataclass
class PipelineConfig:
    top_k: int = 5
    use_filters: bool = True
    mode: str = "dense"          # dense | bm25 | hybrid
    max_context_chars: int = 24000


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient | None, config: PipelineConfig | None = None):
        self.retriever = retriever
        self.llm = llm
        self.config = config or PipelineConfig()

    def answer(self, question: str) -> dict:
        cfg = self.config
        question = (question or "").strip()
        if not question:
            raise ValueError("question must be a non-empty string")
        ret = self.retriever.retrieve(question, k=cfg.top_k, use_filters=cfg.use_filters, mode=cfg.mode)
        retrieved = [
            {"rank": h.rank, "score": round(h.score, 4), "score_type": h.score_type, "chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id,
             "company": h.chunk.company, "fy_label": h.chunk.fy_label, "filename": h.chunk.filename,
             "page_start": h.chunk.page_start, "page_end": h.chunk.page_end, "pages": h.chunk.pages,
             "page_ref": h.chunk.page_ref, "flags": h.chunk.flags, "units": h.chunk.units,
             "basis_hints": h.chunk.basis_hints, "text": h.chunk.text}
            for h in ret.hits
        ]
        base = {
            "question": question,
            "retrieved_chunks": retrieved,
            "filters": {"banks": ret.filters.banks, "years": ret.filters.years, "doc_ids": ret.filter_doc_ids},
            "retrieval_ms": round(ret.total_ms, 2),
            "config": {"embedding_model": self.retriever.model_name, "top_k": cfg.top_k,
                       "use_filters": cfg.use_filters, "mode": cfg.mode, "llm": getattr(self.llm, "model", None)},
        }
        if ret.missing_documents or not ret.hits:
            return base | {"answer": NOT_IN_CORPUS_MSG if ret.missing_documents else "No passages were retrieved.",
                           "abstained": True, "abstention_reason": "requested_document_not_in_corpus"
                           if ret.missing_documents else "no_retrieval_results",
                           "citations": [], "number_checks": [], "warnings": ret.notes, "generation_ms": 0.0,
                           "error": None}
        context, used = build_context(ret.hits, cfg.max_context_chars)
        if self.llm is None:
            return base | {"answer": "", "abstained": False, "abstention_reason": None, "citations": [],
                           "number_checks": [], "warnings": ["Generation disabled: retrieval-only mode."],
                           "generation_ms": 0.0, "error": "no_llm"}
        t0 = time.perf_counter()
        try:
            raw = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(question, context, ret.notes))
        except LLMError as e:
            return base | {"answer": "", "abstained": False, "abstention_reason": None, "citations": [],
                           "number_checks": [], "warnings": [str(e)], "generation_ms": 0.0, "error": str(e)}
        gen_ms = (time.perf_counter() - t0) * 1000
        usage = dict(getattr(self.llm, "last_usage", {}) or {})
        post = postprocess_answer(raw, used)
        if usage.get("prompt_tokens") and usage.get("num_ctx") and usage["prompt_tokens"] >= usage["num_ctx"]:
            post["warnings"].insert(0, "Prompt filled the LLM context window; Ollama may have truncated it.")
        return base | post | {"generation_ms": round(gen_ms, 1), "llm_usage": usage, "n_sources_in_prompt": len(used),
                              "error": None}


def postprocess_answer(raw: str, used: list) -> dict:
    """Deterministic checks on a generated answer. `used` = the SearchHits shown to the LLM as [S1]..[Sn]."""
    text = raw.strip()
    abstained = text.upper().startswith(ABSTAIN_TOKEN) or ABSTAIN_TOKEN in text[:200].upper()
    cited_nums = parse_citation_ids(text)
    warnings = []
    invalid = [n for n in cited_nums if not 1 <= n <= len(used)]
    if invalid:
        warnings.append(f"Answer cites non-existent source(s): {', '.join(f'S{n}' for n in invalid)}")
    valid = [n for n in cited_nums if 1 <= n <= len(used)]
    citations = [citation_record(used[n - 1], n) for n in valid]
    checks = check_numbers(text, [used[n - 1].chunk.text for n in valid], [h.chunk.text for h in used])
    if not abstained and not valid:
        warnings.append("Answer contains no valid source citation; treat it as unsupported.")
    bad_nums = [c.number for c in checks if not c.in_cited_source]
    if not abstained and bad_nums:
        warnings.append("Numbers not found verbatim in the cited sources (may be computed, reformatted or "
                        "unsupported — verify before use): " + ", ".join(bad_nums))
    return {"answer": text, "abstained": abstained, "abstention_reason": "model_abstained" if abstained else None,
            "citations": citations, "number_checks": number_checks_as_dicts(checks), "warnings": warnings}


_default_pipeline: RAGPipeline | None = None


def get_pipeline(settings: Settings | None = None) -> RAGPipeline:
    global _default_pipeline
    if _default_pipeline is None:
        s = settings or Settings()
        _default_pipeline = RAGPipeline(Retriever.from_disk(s.embedding_model, s.chunk_size, s.device),
                                        OllamaClient(s), PipelineConfig(top_k=s.top_k, mode=s.retrieval_mode))
    return _default_pipeline


def answer(question: str) -> dict:
    """Answer a question with the default configuration from `.env`.

    Returns a dict with at least: `answer` (str), `citations` (list of dicts with doc/page), and
    `retrieved_chunks` (list of dicts incl. text, score, page references), plus `abstained`, `warnings`,
    `number_checks` and timing fields.
    """
    return get_pipeline().answer(question)
