"""Public demo (CLOUD_DEMO=1): search without an LLM, limited live answers via Groq, recorded results.

Fixed setup: MPNet, 1,000-token chunks, from deploy/bundle/. Prompt, retrieval and checks are the library's own.
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from bankrag.benchmark import load_questions
from bankrag.budget import (MAX_QUESTION_CHARS, QUESTIONS_PER_SESSION, AnswerCache, Budget, BudgetedLLM, format_wait)
from bankrag.bundle import load_bundle_retriever, load_sources
from bankrag.config import RESULTS_DIR, Settings, groq_api_key
from bankrag.llm import GroqClient
from bankrag.pipeline import PipelineConfig, RAGPipeline

LIVE_TOP_K = 3
RECORDED_DEFAULT = "mpnet_1000_5_on_dense"
GROQ_SUMMARY = RESULTS_DIR / "answers" / "groq_summary.csv"
LIVE_LABEL = ("Live answer from openai/gpt-oss-20b via Groq (3 passages). This live setup scored 7/17 on the benchmark; "
              "the recorded 14/17 is from qwen2.5:7b with 5 passages. See Results.")
EXCERPT_NOTICE = "Passages are short excerpts from banks' public annual reports, shown for demonstration."
OTHER_TABS = "Meanwhile, **Search the reports** and **Recorded benchmark answers** have no limits."
EXAMPLES = ["What was State Bank of India's standalone net profit for FY2025-26?",
            "How did Axis Bank's net interest margin in FY2025-26 compare with FY2024-25?",
            "What was Bank of Baroda's net profit in FY2024-25?"]


# ---------------- shared, loaded once per app process ----------------
@st.cache_resource(show_spinner="Loading the search index and embedding model (first visit after sleep: about a minute)…")
def get_retriever():
    return load_bundle_retriever()


@st.cache_resource
def get_budget() -> Budget:
    return Budget()


@st.cache_resource
def get_answer_cache() -> AnswerCache:
    return AnswerCache()


@st.cache_resource
def get_live_lock():
    return threading.Lock()  # one live call at a time, so identical simultaneous questions use the cache


@st.cache_data
def get_sources() -> dict[str, dict]:
    return {s["doc_id"]: s for s in load_sources()}


# ---------------- recorded results (read from the committed files) ----------------
@st.cache_data
def recorded_summary() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "answers" / "summary.csv")


@st.cache_data
def recorded_answers(config: str) -> dict[str, dict]:
    scores = pd.read_csv(RESULTS_DIR / "answers" / f"scores_{config}.csv").set_index("qid").to_dict("index")
    with open(RESULTS_DIR / "answers" / f"{config}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {r["qid"]: r | {"scores": scores[r["qid"]]} for r in rows}


@st.cache_data
def retrieval_table() -> pd.DataFrame:
    """Hit@3/5/10 and MRR@10 (passage level, filter on), computed from the saved per-question results."""
    df = pd.read_csv(RESULTS_DIR / "retrieval" / "per_question.csv")
    df = df[df["filters"] == "on"]
    hit = df.pivot_table(index=["mode", "model", "chunk_size"], columns="k", values="hit_passage", aggfunc="mean")
    hit.columns = [f"Hit@{k}" for k in hit.columns]
    mrr = df[df["k"] == 10].groupby(["mode", "model", "chunk_size"])["rr_passage"].mean().rename("MRR@10")
    return hit.join(mrr).reset_index()


# ---------------- display helpers ----------------
def plain(text: str) -> str:
    """Escape Markdown, so model output or report text can't add links, images or formatting."""
    return re.sub(r"([\\`*_{}\[\]()<>#+!|~$:-])", r"\\\1", text)


def attribution(p: dict) -> str:
    pages = get_sources().get(p["doc_id"], {}).get("page_count", "?")
    return f"Source: {p['company']}, Annual Report {p['fy_label']} ({p['filename']}, PDF {p['page_ref']} of {pages})"


def show_passages(passages: list[dict], cited: set[str] = frozenset()) -> None:
    for p in passages:
        tag = " · cited" if p["chunk_id"] in cited else ""
        with st.expander(f"S{p['rank']} · {p['company']} {p['fy_label']} · PDF {p['page_ref']} · "
                         f"{p['score_type']} {p['score']:.3f}{tag}"):
            if "table_like" in p["flags"]:
                st.caption("Machine-extracted table: columns may be misaligned.")
            st.text(p["text"])
            st.caption(attribution(p))
    if passages:
        st.caption(EXCERPT_NOTICE)


def show_filter(filters: dict) -> None:
    if filters["doc_ids"]:
        st.info(f"Search restricted to: {', '.join(filters['doc_ids'])}")
    elif filters["doc_ids"] is None:
        st.caption("Searched all 20 reports.")


def show_answer(out: dict) -> None:
    if out["abstained"]:
        st.warning("**No answer given: the reports do not support one.**")
        st.markdown(plain(out["answer"]))
    else:
        st.markdown(plain(out["answer"]))
        unverified = [c["number"] for c in out["number_checks"] if not c["in_cited_source"]]
        if not out["citations"]:
            st.error("The answer cites no source. Treat it as unsupported.")
        if unverified:
            st.warning("Not found verbatim in the cited passages (computed, reformatted or unsupported): "
                       + ", ".join(unverified))
        elif out["number_checks"]:
            st.success("Every figure occurs verbatim in a cited passage (a string match, not proof that it is the "
                       "right figure: check the page).")
    for c in out["citations"]:
        st.markdown(f"- **{c['source']}**: {plain(attribution(c))}")


# ---------------- tabs ----------------
def tab_search() -> None:
    st.write("Finds the most relevant passages in 20 annual reports. No language model is involved and there is no limit.")
    with st.form("search"):
        q = st.text_input("Search", max_chars=MAX_QUESTION_CHARS, key="search_q", placeholder=EXAMPLES[0])
        a, b, c = st.columns(3)
        mode = a.selectbox("Method", ["dense", "bm25", "hybrid"], key="search_mode",
                           help="dense = meaning (MPNet); bm25 = exact words; hybrid = both, fused by rank")
        k = b.slider("Passages", 1, 10, 5, key="search_k")
        use_filters = c.checkbox("Filter by bank / year in the question", value=True, key="search_filter")
        go = st.form_submit_button("Search", type="primary")
    if not go:
        return
    if not q.strip():
        st.error("Please enter a question.")
        return
    out = RAGPipeline(get_retriever(), None, PipelineConfig(top_k=k, use_filters=use_filters, mode=mode)).answer(q)
    show_filter(out["filters"])
    if out["abstained"]:
        st.warning(out["answer"])
    st.caption("Scores compare passages within one method only; they are not probabilities.")
    show_passages(out["retrieved_chunks"])


def ask_live(question: str, settings: Settings) -> dict:
    """{'out': pipeline result, 'cached': bool} or {'limit': message}. Only a sent request uses the visitor's quota."""
    cache, budget = get_answer_cache(), get_budget()
    with get_live_lock():
        if (hit := cache.get(question)) is not None:
            return {"out": hit, "cached": True}
        if st.session_state.get("live_used", 0) >= QUESTIONS_PER_SESSION:
            return {"limit": f"You have used your {QUESTIONS_PER_SESSION} live questions for this visit."}
        llm = BudgetedLLM(GroqClient(settings, temperature=0.0), budget)
        out = RAGPipeline(get_retriever(), llm, PipelineConfig(top_k=LIVE_TOP_K, mode="dense")).answer(question)
        if llm.called:
            st.session_state["live_used"] = st.session_state.get("live_used", 0) + 1
        if llm.denied:
            return {"limit": str(llm.denied)}
        if not out["error"]:
            out["model_called"] = llm.called
            cache.put(question, out)
        return {"out": out, "cached": False}


def tab_ask(settings: Settings) -> None:
    st.caption(LIVE_LABEL)
    if not groq_api_key():
        st.info("Live answers are not configured on this deployment (no Groq API key). " + OTHER_TABS)
        return
    quota = st.empty()
    with st.form("ask"):
        q = st.text_input("Your question", max_chars=MAX_QUESTION_CHARS, key="ask_q", placeholder=EXAMPLES[0])
        go = st.form_submit_button("Ask", type="primary")
    st.caption("Examples: " + " · ".join(EXAMPLES))
    if go:
        st.session_state.pop("live_result", None)
        if not q.strip():
            st.error("Please enter a question.")
        elif len(q) > MAX_QUESTION_CHARS:
            st.error(f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
        else:
            with st.spinner("Searching and asking the model…"):
                st.session_state["live_result"] = ask_live(q.strip(), settings)
    budget = get_budget()
    left, wait = budget.questions_left_today(), budget.wait_seconds()
    mine = max(0, QUESTIONS_PER_SESSION - st.session_state.get("live_used", 0))
    quota.caption(f"Live questions left today for all visitors: about {left} (estimate) · left in your visit: {mine}"
                  + (f" · next one possible in about {format_wait(wait)}" if wait else "")
                  + ". Repeated questions are answered from memory and don't count.")
    res = st.session_state.get("live_result")
    if not res:
        return
    if "limit" in res:
        st.warning(f"{res['limit']} {OTHER_TABS}")
        return
    out = res["out"]
    st.subheader("Answer")
    if out["error"]:
        st.error(f"{out['error']} {OTHER_TABS}")
    else:
        show_filter(out["filters"])
        if out["model_called"]:
            st.caption(f"Model: {out['config']['llm']} via Groq · {LIVE_TOP_K} passages"
                       + (" · repeated question, answered from memory" if res["cached"] else ""))
        else:
            st.caption("No model was called: the question names a report that isn't in the collection.")
        show_answer(out)
    show_passages(out["retrieved_chunks"], {c["chunk_id"] for c in out["citations"]})


def config_label(r: dict) -> str:
    method = f"BM25 · {r['chunk_size']}" if r["mode"] == "bm25" else f"{r['model']} · {r['chunk_size']} · {r['mode']}"
    return f"{method} · top-{r['top_k']}" + (" (default)" if r["config"] == RECORDED_DEFAULT else "")


def tab_recorded() -> None:
    st.write("**Recorded runs, not live.** These are the saved qwen2.5:7b answers (run locally with Ollama) to the 20 "
             "benchmark questions. The reference answers are marked **NEEDS HUMAN VERIFICATION**: they have not been "
             "checked against the PDFs by a person.")
    rows = {r["config"]: r for r in recorded_summary().to_dict("records")}
    names = list(rows)
    cfg = st.selectbox("Recorded configuration", names, index=names.index(RECORDED_DEFAULT), key="rec_cfg",
                       format_func=lambda c: config_label(rows[c]))
    qs = {q["id"]: q for q in load_questions()}
    qid = st.selectbox("Question", list(qs), key="rec_q", format_func=lambda i: f"{i}: {qs[i]['question']}")
    q, r = qs[qid], recorded_answers(cfg)[qid]
    s = r["scores"]
    st.markdown("**Recorded answer (qwen2.5:7b)**")
    st.markdown(plain(r["answer"]))
    for c in r["citations"]:
        st.markdown(f"- **{c['source']}**: {plain(attribution(c))}")
    st.markdown(f"**Reference answer** ({q['verification_status']})")
    st.markdown(plain(q["expected_answer"]))
    if q["answerable"]:
        score = {"Correct figures/facts": s["factual_correct"], "Cites a gold page": s["citation_page_match"],
                 "Abstained": s["abstained"], "LLM judge (qwen2.5:7b, secondary)": s["judge_verdict"]}
    else:
        score = {"Unsupported question: abstained as it should": s["correct_abstention"]}
    st.dataframe(pd.DataFrame({"Check": list(score), "Result": [str(v) for v in score.values()]}), hide_index=True)


def tab_results() -> None:
    st.subheader("Finding the right passage (no LLM)")
    st.write("Share of the 17 answerable questions with a relevant passage in the top 3, 5 or 10, with the bank/year "
             "filter on. One question is about 0.06, so small differences are noise.")
    t = retrieval_table()
    st.dataframe(t, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f") for c in t.columns
                                                    if "@" in c})
    d = t[(t["mode"] == "dense") & (t["model"] == "mpnet") & (t["chunk_size"] == 1000)].iloc[0]
    st.write(f"The live tab uses dense search with MPNet/1,000 and the top 3 passages: **Hit@3 {d['Hit@3']:.2f}**, "
             f"against Hit@5 {d['Hit@5']:.2f} for the recorded default.")
    st.subheader("Recorded answers: qwen2.5:7b, run locally")
    st.write("Automatic checks on 17 answerable and 3 unsupported questions. Reference answers: NEEDS HUMAN VERIFICATION.")
    st.dataframe(pd.DataFrame([{
        "Configuration": config_label(r), "Correct": f"{round(r['factual_correct_rate'] * 17)}/17",
        "Cites a gold page": f"{round(r['citation_page_match_rate'] * 17)}/17",
        "Abstained wrongly": f"{round(r['over_abstention_rate'] * 17)}/17",
        "Abstained on unsupported": f"{round(r['correct_abstention_rate'] * 3)}/3",
    } for r in recorded_summary().to_dict("records")]), hide_index=True)
    st.subheader("Groq model: separate benchmark run")
    if GROQ_SUMMARY.exists():
        st.write("The model used by the live tab, on the same 20 questions. Not directly comparable with the table "
                 "above: both the model and the number of passages differ.")
        st.write("Both rows score the same 20 answers. The character clean-up was **added after the first run**: the "
                 "model wrote citations as 【S1】 and used special spaces and hyphens that the checks can't read. The "
                 "clean-up turns them into plain characters; the wording, the checks and the scorer are unchanged. "
                 "The live tab uses it.")
        st.dataframe(pd.DataFrame([{
            "Model": r["llm"], "Provider": r["provider"], "Top-k": r["top_k"], "Date": r["date"],
            "Answers scored": r["answer_text"],
            "Correct": f"{round(r['factual_correct_rate'] * 17)}/17",
            "Cites a gold page": f"{round(r['citation_page_match_rate'] * 17)}/17",
            "Abstained wrongly": f"{round(r['over_abstention_rate'] * 17)}/17",
            "Abstained on unsupported": f"{round(r['correct_abstention_rate'] * 3)}/3",
        } for r in pd.read_csv(GROQ_SUMMARY).to_dict("records")]), hide_index=True)
    else:
        st.info("Not run yet.")


def render(settings: Settings) -> None:
    st.title("Bank Annual Report Search and Q&A")
    st.caption("20 annual reports: SBI, HDFC Bank, ICICI Bank, Axis Bank and Kotak Mahindra Bank, FY2023–FY2026. "
               "Page numbers are PDF pages. Check figures against the cited page before relying on them.")
    search, ask, recorded, results = st.tabs(["Search the reports", "Ask (live, Groq)", "Recorded benchmark answers",
                                              "Results"])
    with search:
        tab_search()
    with ask:
        tab_ask(settings)
    with recorded:
        tab_recorded()
    with results:
        tab_results()
    st.divider()
    st.caption(f"{EXCERPT_NOTICE} This free app sleeps after 12 idle hours; the first visit after that takes longer. "
               f"UTC day {datetime.now(timezone.utc):%Y-%m-%d}.")
