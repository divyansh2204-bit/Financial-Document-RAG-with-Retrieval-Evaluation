import re

from bankrag.llm import LLMError
from bankrag.pipeline import NOT_IN_CORPUS_MSG, PipelineConfig, RAGPipeline
from bankrag.prompting import ABSTAIN_TOKEN, SYSTEM_PROMPT, build_context

from .conftest import FakeLLM
from .test_retrieval import make_retriever


def pipeline(demo_chunks, reply, **cfg):
    llm = FakeLLM(reply)
    return RAGPipeline(make_retriever(demo_chunks), llm, PipelineConfig(**cfg)), llm


def first_source_with(user_prompt: str, needle: str) -> int:
    blocks = re.split(r"(?=^\[S\d+\] )", user_prompt, flags=re.M)
    for b in blocks:
        m = re.match(r"\[S(\d+)\]", b)
        if m and needle in b:
            return int(m.group(1))
    raise AssertionError("needle not in any source")


def test_answer_returns_stable_interface(demo_chunks):
    def reply(user):
        n = first_source_with(user, "1,234.50")
        return f"The standalone net profit was ₹1,234.50 crore [S{n}]."
    p, llm = pipeline(demo_chunks, reply, top_k=4)
    out = p.answer("What was Demo Bank's standalone net profit in FY2024-25?")
    assert {"answer", "citations", "retrieved_chunks"} <= set(out)
    assert out["citations"] and out["citations"][0]["doc_id"] == "demo_fy2025"
    assert out["citations"][0]["page_start"] == 2 and "PDF p. 2" in out["citations"][0]["label"]
    assert out["number_checks"][0]["in_cited_source"] is True
    assert not out["abstained"] and out["warnings"] == []
    assert all("text" in rc and "page_ref" in rc for rc in out["retrieved_chunks"])


def test_prompt_instructs_grounding_and_abstention(demo_chunks):
    p, llm = pipeline(demo_chunks, f"{ABSTAIN_TOKEN}: not in sources.")
    p.answer("Demo Bank FY2024-25 capital adequacy?")
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert "ONLY the numbered sources" in system and ABSTAIN_TOKEN in system
    assert "standalone" in system and "unit" in system
    assert "[S1] Demo Bank (synthetic) — Annual Report" in user and "PDF p" in user


def test_model_abstention(demo_chunks):
    p, _ = pipeline(demo_chunks, f"{ABSTAIN_TOKEN}: the sources do not mention dividends.")
    out = p.answer("What dividend did Demo Bank pay in FY2024-25?")
    assert out["abstained"] and out["abstention_reason"] == "model_abstained" and out["citations"] == []


def test_unsupported_document_short_circuits_without_llm(demo_chunks):
    p, llm = pipeline(demo_chunks, "should not be called")
    out = p.answer("What was Demo Bank's net profit in FY2031?")
    assert out["abstained"] and out["answer"] == NOT_IN_CORPUS_MSG
    assert out["abstention_reason"] == "requested_document_not_in_corpus"
    assert llm.calls == []


def test_unsupported_numbers_and_missing_citations_are_flagged(demo_chunks):
    p, _ = pipeline(demo_chunks, "Net profit was ₹9,99,999 crore.")
    out = p.answer("Demo Bank net profit FY2024-25?")
    assert any("no valid source citation" in w for w in out["warnings"])
    assert any("9,99,999" in w for w in out["warnings"])
    assert out["number_checks"][0]["status"] == "NOT found in any retrieved passage"


def test_invalid_citation_marker(demo_chunks):
    p, _ = pipeline(demo_chunks, "Profit was ₹1,234.50 crore [S9].", top_k=3)
    out = p.answer("Demo Bank net profit FY2024-25?")
    assert any("non-existent source" in w for w in out["warnings"])
    assert out["citations"] == []


def test_llm_error_is_reported(demo_chunks):
    class Broken:
        model = "broken"

        def generate(self, s, u):
            raise LLMError("Cannot reach Ollama")
    p = RAGPipeline(make_retriever(demo_chunks), Broken())
    out = p.answer("Demo Bank deposits FY2025-26?")
    assert out["error"] and "Ollama" in out["warnings"][0] and out["retrieved_chunks"]


def test_retrieval_only_mode(demo_chunks):
    p = RAGPipeline(make_retriever(demo_chunks), None)
    out = p.answer("Demo Bank deposits FY2025-26?")
    assert out["error"] == "no_llm" and out["retrieved_chunks"]


def test_context_budget(demo_chunks):
    from bankrag.index import SearchHit
    hits = [SearchHit(c, 0.5, i + 1) for i, c in enumerate(demo_chunks)]
    ctx, used = build_context(hits, max_chars=600)
    assert len(used) >= 1 and len(ctx) <= 600 + len(hits[0].chunk.text) + 200
    assert ctx.startswith("[S1] ")


def test_empty_question_rejected(demo_chunks):
    import pytest
    p, _ = pipeline(demo_chunks, "x")
    with pytest.raises(ValueError):
        p.answer("   ")
