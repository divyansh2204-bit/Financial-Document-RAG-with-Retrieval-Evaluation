"""Cloud demo: Groq client (mocked HTTP), budget, bundle, recorded results and the app itself. No network calls."""
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import requests

from bankrag import budget as B
from bankrag import llm as L
from bankrag.benchmark import load_questions
from bankrag.bundle import BUNDLE_DIR, load_bundle_index, load_sources
from bankrag.config import CACHE_DIR, PROCESSED_DIR, RESULTS_DIR, Settings
from bankrag.index import ChunkIndex
from bankrag.retrieval import Retriever

from .conftest import HashEmbedder

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app" / "streamlit_app.py"
sys.path.insert(0, str(APP.parent))
FAKE_KEY = "test-key-not-real-0123456789"
Q = "What was HDFC Bank's capital adequacy ratio at the end of FY2025-26?"


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = f"server text {FAKE_KEY}"

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def ok(text="The ratio was 19.7% [S1].", total=3000):
    return Resp(body={"choices": [{"message": {"content": text}}],
                      "usage": {"prompt_tokens": total - 100, "completion_tokens": 100, "total_tokens": total}})


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("LLM_PROVIDER", "CLOUD_DEMO", "GROQ_MODEL", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    def no_network(*a, **k):
        raise AssertionError("unexpected network call")
    monkeypatch.setattr(L.requests, "post", no_network)


@pytest.fixture
def groq(monkeypatch):
    """Install a fake Groq endpoint; returns the list of requests it received."""
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    calls = []

    def install(reply):
        def post(url, json=None, headers=None, timeout=None):
            calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
            r = reply(len(calls)) if callable(reply) else reply
            if isinstance(r, Exception):
                raise r
            return r
        monkeypatch.setattr(L.requests, "post", post)
        return calls
    return install


# ---------------- Groq client ----------------
def test_groq_success(groq):
    calls = groq(ok())
    c = L.GroqClient()
    assert c.generate("sys", "user") == "The ratio was 19.7% [S1]."
    p = calls[0]["json"]
    assert calls[0]["url"] == "https://api.groq.com/openai/v1/chat/completions" and calls[0]["timeout"]
    assert p["model"] == "openai/gpt-oss-20b" and p["temperature"] == 0 and p["reasoning_effort"] == "low"
    assert p["max_completion_tokens"] == L.GROQ_MAX_OUTPUT_TOKENS
    assert [m["content"] for m in p["messages"]] == ["sys", "user"]
    assert c.last_usage["total_tokens"] == 3000


@pytest.mark.parametrize("reply, needle", [
    (Resp(429, headers={"retry-after": "17"}), "17 seconds"), (Resp(429), "minute"), (Resp(401), "key"),
    (Resp(413), "too long"), (Resp(503), "503"), (Resp(400), "400"), (Resp(200), "unexpected"),
    (requests.Timeout(FAKE_KEY), "in time"), (requests.ConnectionError(FAKE_KEY), "reach Groq"),
    (ok(""), "output limit"),
])
def test_groq_errors_are_friendly_and_never_contain_the_key(groq, reply, needle, caplog):
    groq(reply)
    with caplog.at_level(logging.DEBUG), pytest.raises(L.LLMError) as e:
        L.GroqClient().generate("s", "u")
    assert needle in str(e.value)
    assert FAKE_KEY not in str(e.value) + repr(e.value) + caplog.text
    if getattr(reply, "status_code", 0) == 429:
        assert isinstance(e.value, L.LLMRateLimitError)
        assert e.value.retry_after == (17 if reply.headers else None)


def test_groq_output_characters_are_cleaned(groq):
    raw = "It rose to 1\u202f234.5\u00a0crore in FY\u20092025\u201126【S1】【S3】 – see “notes”."
    clean = "It rose to 1 234.5 crore in FY 2025-26[S1][S3] – see “notes”."
    groq(ok(raw))
    assert L.GroqClient().generate("s", "u") == clean
    assert L.clean_groq_text(clean) == clean        # nothing else is touched


def test_ollama_output_is_not_cleaned(monkeypatch):
    raw = "x\u202f【S1】"
    monkeypatch.setattr(L.requests, "post", lambda *a, **k: Resp(body={"message": {"content": raw}}))
    assert L.OllamaClient().generate("s", "u") == raw


def test_missing_key_makes_no_call():
    with pytest.raises(L.LLMError, match="not configured"):
        L.GroqClient().generate("s", "u")


def test_key_is_not_in_settings_or_client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    s = Settings()
    assert FAKE_KEY not in repr(s) and FAKE_KEY not in repr(vars(L.GroqClient(s)))


def test_provider_default_is_ollama(monkeypatch):
    s = Settings()
    assert s.llm_provider == "ollama" and s.cloud_demo is False
    assert isinstance(L.make_llm(s), L.OllamaClient)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert isinstance(L.make_llm(Settings()), L.GroqClient)
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(ValueError):
        L.make_llm(Settings())


# ---------------- budget ----------------
class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_token_pacing_per_minute():
    clk = Clock()
    b = B.Budget(clock=clk)
    b.reserve(4000)
    with pytest.raises(B.BudgetExceeded) as e:
        b.reserve(4000)
    assert e.value.wait_s == pytest.approx(60) and "60 seconds" in str(e.value)
    clk.t += 45
    assert b.wait_seconds(4000) == pytest.approx(15) and b.wait_seconds(3000) == 0
    clk.t += 15.1
    b.reserve(4000)
    assert b.wait_seconds(7001) is None  # never fits


def test_request_pacing_per_minute():
    b = B.Budget(clock=Clock())
    for _ in range(8):
        b.reserve(10)
    with pytest.raises(B.BudgetExceeded):
        b.reserve(10)


def test_daily_request_and_token_caps_reset_at_utc_midnight():
    for tokens, n in ((10, 90), (6000, 30)):  # 90 requests, or 30 x 6,000 = 180,000 tokens
        clk = Clock(1_800_000_000.0 // 86400 * 86400 + 60)  # just after a UTC midnight
        b = B.Budget(clock=clk)
        for _ in range(n):
            b.reserve(tokens)
            clk.t += 61
        assert b.questions_left_today() == 0
        with pytest.raises(B.BudgetExceeded) as e:
            b.reserve(tokens)
        assert e.value.wait_s > 3600 and " h " in str(e.value)
        clk.t += e.value.wait_s + 1
        b.reserve(tokens)


def test_settle_uses_actual_tokens_and_429_blocks(groq):
    clk = Clock()
    b = B.Budget(clock=clk)
    groq(lambda n: ok(total=2000) if n == 1 else Resp(429, headers={"retry-after": "30"}))
    w = B.BudgetedLLM(L.GroqClient(), b)
    w.generate("s" * 2800, "u" * 2800)
    assert b._day_tokens == 2000 and w.called
    with pytest.raises(L.LLMRateLimitError):
        w.generate("s", "u")
    assert b.wait_seconds(10) == pytest.approx(30) and b._day_requests == 2 and b._day_tokens == 2000


def test_denied_call_sends_nothing(groq):
    calls = groq(ok())
    w = B.BudgetedLLM(L.GroqClient(), B.Budget(B.Limits(requests_per_day=0), clock=Clock()))
    with pytest.raises(B.BudgetExceeded):
        w.generate("s", "u")
    assert calls == [] and not w.called and w.denied


def test_question_normalisation_and_cache():
    c = B.AnswerCache(max_items=2)
    c.put("What  was SBI's profit?", {"a": 1})
    assert c.get("what was sbi's PROFIT") == {"a": 1} and c.get("what was axis' profit") is None
    c.put("b", {})
    c.put("c", {})
    assert c.get("What was SBI's profit?") is None  # oldest dropped


# ---------------- bundle ----------------
def test_bundle_sources_complete():
    src = load_sources()
    assert len(src) == 20 and {s["doc_id"] for s in src} == set(load_bundle_index().doc_ids())
    assert sum(int(s["page_count"]) for s in src) == 10394


def test_bundle_matches_original_for_all_questions():
    orig = PROCESSED_DIR / "chunks" / "mpnet_c1000.jsonl"
    if not orig.exists():
        pytest.skip("original index not present (fresh clone)")
    from bankrag.embeddings import load_model
    model = load_model("mpnet", "cpu")
    a = Retriever(ChunkIndex.load(CACHE_DIR / "mpnet_c1000", orig), model, "mpnet")
    b = Retriever(load_bundle_index(), model, "mpnet")
    for q in load_questions():
        x, y = (r.retrieve(q["question"], k=10) for r in (a, b))
        assert [(h.chunk, h.score) for h in x.hits] == [(h.chunk, h.score) for h in y.hits]


# ---------------- recorded results ----------------
def test_hit_at_k_equals_saved_summary():
    import cloud_demo
    t = cloud_demo.retrieval_table()
    s = pd.read_csv(RESULTS_DIR / "retrieval" / "summary.csv")
    s = s[s["filters"] == "on"]
    assert len(t) == s.groupby(["mode", "model", "chunk_size"]).ngroups
    for r in t.to_dict("records"):
        g = s[(s["mode"] == r["mode"]) & (s["model"] == r["model"]) & (s["chunk_size"] == r["chunk_size"])].set_index("k")
        for k in (3, 5, 10):
            assert round(r[f"Hit@{k}"], 4) == g.loc[k, "hit_rate_passage"]
        assert round(r["MRR@10"], 4) == g.loc[10, "mrr_passage"]
    d = t[(t["mode"] == "dense") & (t["model"] == "mpnet") & (t["chunk_size"] == 1000)].iloc[0]
    assert d["Hit@3"] == pytest.approx(9 / 17)


def test_groq_results_keep_both_scores():
    name = "groq_gpt-oss-20b_mpnet_1000_3_dense"
    out = RESULTS_DIR / "answers"
    raw, cleaned = ([json.loads(x) for x in open(out / f"{n}.jsonl")] for n in (name, f"{name}_cleaned"))
    assert len(raw) == len(cleaned) == 20 and any("【" in r["answer"] for r in raw)
    assert [c["answer"] for c in cleaned] == [L.clean_groq_text(r["answer"]) for r in raw]
    s = pd.read_csv(out / "groq_summary.csv")
    assert s["answer_text"].tolist() == ["as saved (first run)", "after character clean-up"]
    for r, n in zip(s.to_dict("records"), (name, f"{name}_cleaned")):
        d = pd.read_csv(out / f"scores_{n}.csv")
        assert r["factual_correct_rate"] == round((d["factual_correct"] == True).sum() / 17, 4)  # noqa: E712
    assert "groq" not in (out / "summary.csv").read_text().lower()


# ---------------- the app ----------------
@pytest.fixture
def app(monkeypatch, tmp_path):
    """Cloud-mode AppTest factory with an offline embedder and an empty shared budget/cache."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import cloud_demo
    st.cache_resource.clear()
    monkeypatch.setenv("CLOUD_DEMO", "1")
    index = load_small_index()
    monkeypatch.setattr(cloud_demo, "get_retriever", lambda: Retriever(index, HashEmbedder(768), "mpnet"))

    def make():
        at = AppTest.from_file(str(APP), default_timeout=60).run()
        assert not at.exception
        return at
    yield make
    st.cache_resource.clear()


_small = {}


def load_small_index():
    if not _small:
        _small["i"] = load_bundle_index()
    return _small["i"]


def ask(at, q):
    at.text_input(key="ask_q").input(q)
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert not at.exception
    return at


def texts(at):
    return " ".join(str(e.value) for kind in ("markdown", "caption", "warning", "info", "error", "success", "text")
                    for e in getattr(at, kind))


def test_app_without_key(app):
    at = app()
    assert [t.label for t in at.tabs] == ["Search the reports", "Ask (live, Groq)", "Recorded benchmark answers", "Results"]
    assert "Live answers are not configured" in texts(at)
    assert not any(b.label == "Ask" for b in at.button)


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_search_tab_needs_no_llm(app, mode):
    at = app()
    at.text_input(key="search_q").input(Q)
    at.selectbox(key="search_mode").select(mode)
    next(b for b in at.button if b.label == "Search").click()
    at.run()
    assert not at.exception and len(at.expander) == 5
    assert all("HDFC Bank 2025-26" in e.label and "PDF p" in e.label for e in at.expander)
    t = texts(at)
    assert t.count("Source: HDFC Bank, Annual Report 2025-26 (hdfc_fy2026.pdf") == 5
    assert "short excerpts from banks' public annual reports" in t


def test_live_answer_cache_and_session_limits(app, groq):
    import cloud_demo
    calls = groq(ok())
    a, b = app(), app()
    cloud_demo.get_budget().limits = B.Limits(requests_per_minute=99, tokens_per_minute=10**6)
    ask(a, Q)
    t = texts(a)
    assert len(calls) == 1 and "Model: openai/gpt-oss-20b via Groq" in t
    assert ("Live answer from openai/gpt-oss-20b via Groq (3 passages). This live setup scored 7/17 on the benchmark; "
            "the recorded 14/17 is from qwen2.5:7b with 5 passages. See Results.") in [c.value for c in a.caption]
    assert calls[0]["json"]["messages"][1]["content"].count("PDF p") >= 3
    assert len(a.expander) == 3 and FAKE_KEY not in t
    ask(b, Q.lower() + "  ")                       # same question from another visitor: no call, no quota used
    assert len(calls) == 1 and "answered from memory" in texts(b) and "in your visit: 5" in texts(b)
    for i in range(4):
        ask(a, f"{Q} variant {i}")
    assert len(calls) == 5
    ask(a, f"{Q} variant 9")
    assert len(calls) == 5 and "used your 5 live questions" in texts(a)
    ask(b, f"{Q} variant 10")                      # the other session has its own counter
    assert len(calls) == 6 and "in your visit: 4" in texts(b)


def test_daily_cap_and_pacing_messages(app, groq):
    import cloud_demo
    calls = groq(ok(total=6900))
    at = app()
    ask(at, Q)
    ask(at, Q + " again")
    assert len(calls) == 1 and "Next live question possible in about" in texts(at) and "Search the reports" in texts(at)
    cloud_demo.get_budget()._day_requests = 90
    ask(at, Q + " later")
    assert len(calls) == 1 and "questions left today for all visitors: about 0" in texts(at)


def test_missing_report_uses_no_call_or_quota(app, groq):
    calls = groq(ok())
    at = ask(app(), "What was State Bank of India's net profit for FY2027?")
    assert calls == [] and "No model was called" in texts(at) and "in your visit: 5" in texts(at)


def test_question_length_cap(app, groq):
    calls = groq(ok())
    at = app()
    assert at.text_input(key="ask_q").max_chars == B.MAX_QUESTION_CHARS == 300
    ask(at, "x" * 301)
    assert calls == [] and "Please" in texts(at)   # Streamlit drops over-long input before the app sees it


def test_model_output_cannot_inject_markdown(app, groq):
    groq(ok("![x](https://evil.example/a.png) [click](https://evil.example) [S1]"))
    at = ask(app(), Q)
    assert not any(re.search(r"(?<!\\)\]\((?=https)", m.value) for m in at.markdown)


def test_recorded_tab_shows_saved_answers(app):
    import cloud_demo
    at = app()
    for cfg in ("mpnet_1000_5_on_dense", "minilm_250_5_on_dense"):
        saved = {r["qid"]: r for r in map(json.loads, open(RESULTS_DIR / "answers" / f"{cfg}.jsonl"))}
        scores = pd.read_csv(RESULTS_DIR / "answers" / f"scores_{cfg}.csv").set_index("qid")
        at.selectbox(key="rec_cfg").select(cfg)
        for qid in ("Q01", "Q17", "Q18"):
            at.selectbox(key="rec_q").select(qid).run()
            assert not at.exception
            shown = [m.value for m in at.markdown]
            assert cloud_demo.plain(saved[qid]["answer"]) in shown
            assert "NEEDS HUMAN VERIFICATION" in texts(at) and "Recorded runs, not live" in texts(at)
            col = "factual_correct" if qid != "Q18" else "correct_abstention"
            assert any(str(scores.loc[qid, col]) in d.value.get("Result", pd.Series(dtype=str)).tolist() for d in at.dataframe)


def test_results_tab_shows_saved_metrics(app):
    at = app()
    t = next(d.value for d in at.dataframe if "Correct" in d.value.columns and "Configuration" in d.value.columns)
    s = pd.read_csv(RESULTS_DIR / "answers" / "summary.csv")
    assert t["Correct"].tolist() == [f"{round(x * 17)}/17" for x in s["factual_correct_rate"]]
    assert t.loc[t["Configuration"].str.contains("default"), "Correct"].tolist() == ["14/17"]
    assert "Hit@3 0.53" in texts(at)
    g = next(d.value for d in at.dataframe if "Provider" in d.value.columns)
    assert g["Answers scored"].tolist() == ["as saved (first run)", "after character clean-up"]
    assert g["Correct"].tolist() == ["5/17", "7/17"] and "added after the first run" in texts(at)


def test_cloud_demo_off_is_the_local_app(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CLOUD_DEMO", "0")
    monkeypatch.setattr(L.requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError()))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "Bank Annual Report RAG" and not at.tabs


def test_live_app_does_not_import_pymupdf():
    code = "import sys; sys.path.insert(0, 'app'); import cloud_demo; print('pymupdf' in sys.modules or 'fitz' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True).stdout.strip() == "False"


# ---------------- repository hygiene ----------------
def test_tracked_files_are_safe():
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")[:-1]
    allowed = {"deploy/bundle/index.faiss"}
    bad = [f for f in files if f not in allowed and re.search(
        r"\.pdf$|\.npy$|\.faiss$|pages\.jsonl$|(^|/)\.env$|secrets\.toml$|^data/(raw|processed|cache)/|\.venv", f, re.I)]
    assert bad == []
    assert {p.name for p in BUNDLE_DIR.iterdir()} == {"chunks.jsonl.gz", "index.faiss", "chunk_ids.json", "sources.csv"}
    key = re.compile(rb"gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{24,}|hf_[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|AKIA[A-Z0-9]{16}|BEGIN [A-Z ]{0,12}PRIVATE KEY")
    for f in files:
        p = ROOT / f
        assert p.stat().st_size < 95_000_000, f
        assert not key.search(p.read_bytes()), f"key-like string in {f}"
