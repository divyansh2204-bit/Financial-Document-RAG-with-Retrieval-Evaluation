"""Streamlit UI for the bank annual report RAG system.

Run:  .venv/bin/streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bankrag  # noqa: E402,F401  (sets the macOS OpenMP workaround before torch/faiss load)
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from bankrag.config import EMBEDDING_MODELS, Settings  # noqa: E402
from bankrag.llm import list_models, make_llm  # noqa: E402
from bankrag.pipeline import PipelineConfig, RAGPipeline  # noqa: E402
from bankrag.retrieval import Retriever, available_chunk_sets  # noqa: E402

st.set_page_config(page_title="Bank Annual Report RAG", layout="wide")
settings = Settings()

if settings.cloud_demo:  # CLOUD_DEMO=1: the public demo (app/cloud_demo.py); otherwise the local app below
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cloud_demo import render

    render(settings)
    st.stop()

st.title("Bank Annual Report RAG")
st.caption("Answers come only from retrieved passages of 20 annual reports (SBI, HDFC Bank, ICICI Bank, Axis Bank, "
           "Kotak Mahindra Bank; FY2023–FY2026). Page numbers are physical PDF pages. Always check figures "
           "against the cited page before relying on them.")

# ---------------- sidebar: configuration ----------------
sets = available_chunk_sets()
with st.sidebar:
    st.header("Retrieval settings")
    if not sets:
        st.error("No FAISS index found. Build one first:\n\n`python scripts/extract_corpus.py`\n\n"
                 "`python scripts/build_indexes.py --models minilm --sizes 250`")
        st.stop()
    models = sorted({m for m, _ in sets})
    default_model = next((k for k, v in EMBEDDING_MODELS.items() if v == settings.embedding_model), models[0])
    model_key = st.selectbox("Embedding model", models, index=models.index(default_model) if default_model in models else 0,
                             format_func=lambda k: f"{k} ({EMBEDDING_MODELS.get(k, k)})")
    sizes = sorted(s for m, s in sets if m == model_key)
    chunk_size = st.selectbox("Chunk size (tokens)", sizes,
                              index=sizes.index(settings.chunk_size) if settings.chunk_size in sizes else 0)
    top_k = st.slider("Top-k passages", 1, 10, settings.top_k)
    use_filters = st.checkbox("Filter by bank / financial year named in the question", value=True,
                              help="Restricts search to the matching reports, e.g. 'HDFC Bank FY2025-26'.")
    modes = ["dense", "hybrid", "bm25"]
    mode = st.selectbox("Retrieval method", modes, index=modes.index(settings.retrieval_mode)
                        if settings.retrieval_mode in modes else 0,
                        help="dense = FAISS cosine; bm25 = keyword; hybrid = reciprocal-rank fusion of both")
    st.header("Generation settings")
    available_llms = list_models(settings)
    groq = settings.llm_provider == "groq"
    generate = st.checkbox(f"Generate an answer with {'Groq' if groq else 'the local LLM'}", value=bool(available_llms))
    if not available_llms and groq:
        st.warning("GROQ_API_KEY is not set. Retrieval still works.")
    elif not available_llms:
        st.warning(f"Ollama is not reachable at {settings.ollama_base_url}. Retrieval still works; "
                   "start Ollama (`ollama serve`) and pull a model (`ollama pull qwen2.5:7b`) to enable answers.")
    llm_name = st.selectbox(f"LLM ({'Groq' if groq else 'Ollama'})",
                            available_llms or [settings.groq_model if groq else settings.ollama_model],
                            index=(available_llms.index(settings.ollama_model)
                                   if settings.ollama_model in available_llms else 0))
    temperature = st.slider("Temperature", 0.0, 1.0, float(settings.temperature), 0.1)


@st.cache_resource(show_spinner="Loading embedding model and FAISS index…")
def get_retriever(mk: str, size: int) -> Retriever:
    return Retriever.from_disk(EMBEDDING_MODELS.get(mk, mk), size, settings.device)


try:
    retriever = get_retriever(model_key, chunk_size)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the index: {e}")
    st.stop()

examples = [
    "What was State Bank of India's standalone net profit for FY2025-26?",
    "How did Axis Bank's net interest margin in FY2025-26 compare with FY2024-25?",
    "What were ICICI Bank's total deposits at March 31, 2026?",
    "What was Bank of Baroda's net profit in FY2024-25?",
]
ex = st.selectbox("Example questions (optional)", [""] + examples)
question = st.text_input("Your question", value=ex, placeholder="e.g. What was HDFC Bank's capital adequacy ratio in FY2025-26?")
go_btn = st.button("Ask", type="primary")

if go_btn:
    if not question.strip():
        st.error("Please enter a question.")
        st.stop()
    llm = make_llm(settings, model=llm_name, temperature=temperature) if generate else None
    pipe = RAGPipeline(retriever, llm, PipelineConfig(top_k=top_k, use_filters=use_filters, mode=mode))
    with st.spinner("Retrieving" + (" and generating…" if llm else "…")):
        out = pipe.answer(question)

    f = out["filters"]
    if f["doc_ids"]:
        st.info(f"Search restricted to: {', '.join(f['doc_ids'])}")
    elif f["doc_ids"] == []:
        pass
    else:
        st.caption("No bank/year detected in the question: searched all 20 reports.")

    st.subheader("Answer")
    if out.get("error") == "no_llm":
        st.info("Generation is switched off — showing retrieved passages only.")
    elif out.get("error"):
        st.error(f"Generation failed: {out['error']}")
    elif out["abstained"]:
        st.warning("**Unsupported question — no answer given.**\n\n" + out["answer"])
    else:
        st.markdown(out["answer"])
        unverified = [c for c in out["number_checks"] if not c["in_cited_source"]]
        if not out["citations"]:
            st.error("The answer cites no source. Treat it as UNSUPPORTED.")
        if unverified:
            st.warning("These figures were NOT found verbatim in the cited passages — they may be computed, "
                       "reformatted or unsupported. Do not treat them as verified: "
                       + ", ".join(f"`{c['number']}` ({c['status']})" for c in unverified))
        elif out["number_checks"]:
            st.success("Every figure in the answer occurs verbatim in a cited passage "
                       "(a string match, not proof that it is the right figure — check the page).")
        for w in out["warnings"]:
            if not w.startswith("Numbers not found"):
                st.caption(f"⚠️ {w}")
    if out["retrieved_chunks"]:
        st.caption(f"Retrieval {out['retrieval_ms']:.0f} ms · generation {out['generation_ms'] / 1000:.1f} s · "
                   f"model {out['config']['embedding_model']} · chunk {chunk_size} tokens")

    if out["citations"]:
        st.subheader("Sources cited")
        for c in out["citations"]:
            st.markdown(f"- **{c['source']}** — {c['company']}, Annual Report {c['fy_label']} — "
                        f"`{c['filename']}`, PDF {c['page_ref']} (cosine similarity {c['score']:.3f})")

    if out["retrieved_chunks"]:
        st.subheader("Retrieved passages")
        df = pd.DataFrame([{"S#": f"S{r['rank']}", "report": f"{r['company']} {r['fy_label']}",
                            "pages": r["page_ref"], "cosine": r["score"], "score_type": r["score_type"]} for r in out["retrieved_chunks"]])
        fig = go.Figure(go.Bar(x=df["cosine"], y=df["S#"] + " · " + df["report"] + " · " + df["pages"],
                               orientation="h", marker_color="#4C78A8",
                               hovertemplate="%{y}<br>cosine %{x:.3f}<extra></extra>"))
        fig.update_layout(height=60 + 32 * len(df), margin=dict(l=10, r=10, t=10, b=30),
                          yaxis=dict(autorange="reversed"), xaxis_title=("BM25 score" if mode == "bm25" else "cosine similarity (higher = closer)"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Scores are only comparable within one embedding model / method; they are not probabilities. "
                   "In hybrid mode the order comes from rank fusion and the bar shows each passage's cosine.")
        cited = {c["chunk_id"] for c in out["citations"]}
        for r in out["retrieved_chunks"]:
            tag = " ✅ cited" if r["chunk_id"] in cited else ""
            notes = []
            if "table_like" in r["flags"]:
                notes.append("machine-extracted table — columns may be misaligned")
            if r["units"]:
                notes.append("units on page: " + ", ".join(r["units"]))
            if r["basis_hints"]:
                notes.append("page header: " + ", ".join(r["basis_hints"]))
            with st.expander(f"S{r['rank']} · {r['company']} {r['fy_label']} · PDF {r['page_ref']} · "
                             f"{r['score_type']} {r['score']:.3f}{tag}"):
                if notes:
                    st.caption(" · ".join(notes))
                st.text(r["text"])
                st.caption(f"chunk_id: {r['chunk_id']} · file: {r['filename']}")
