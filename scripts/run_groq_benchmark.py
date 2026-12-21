"""The 20 benchmark questions with the live app's setup: dense MPNet/1000, top-3, Groq. Deterministic scoring only.

Separate from the recorded qwen2.5:7b runs: writes its own files and never touches summary.csv.
  results/answers/groq_gpt-oss-20b_mpnet_1000_3_dense.jsonl        answers (resumable; no passage text)
  results/answers/scores_groq_gpt-oss-20b_mpnet_1000_3_dense.csv   deterministic scores
  results/answers/groq_summary.csv                                 one labelled row (model, provider, top-k, date)

Paced to <= 6 requests and <= 7,000 estimated tokens per rolling minute (about 20-25 minutes in total). Needs
GROQ_API_KEY in .env. If interrupted, run it again: answered questions are kept, failed ones are retried.
"""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from bankrag.answer_eval import score_answer  # noqa: E402
from bankrag.benchmark import load_questions  # noqa: E402
from bankrag.budget import Budget, BudgetedLLM, Limits  # noqa: E402
from bankrag.bundle import load_bundle_retriever  # noqa: E402
from bankrag.config import RESULTS_DIR, ROOT, Settings, groq_api_key  # noqa: E402
from bankrag.llm import GroqClient  # noqa: E402
from bankrag.pipeline import PipelineConfig, RAGPipeline  # noqa: E402
from run_answer_eval import summarise  # noqa: E402

NAME = "groq_gpt-oss-20b_mpnet_1000_3_dense"
OUT = RESULTS_DIR / "answers"
TOP_K, MAX_ATTEMPTS = 3, 3


def main() -> None:
    if subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT).returncode != 0:
        raise SystemExit(".env is not git-ignored; refusing to run")
    if not groq_api_key():
        raise SystemExit("GROQ_API_KEY is not set (add it to .env)")
    client = GroqClient(Settings(), model="openai/gpt-oss-20b")
    retriever, budget = load_bundle_retriever(), Budget(Limits(requests_per_minute=6))
    path = OUT / f"{NAME}.jsonl"
    done = {r["qid"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
    qs, requests_now = load_questions(), 0
    for q in qs:
        if q["id"] in done:
            continue
        attempts = 0
        while True:
            llm = BudgetedLLM(client, budget)
            res = RAGPipeline(retriever, llm, PipelineConfig(top_k=TOP_K, mode="dense")).answer(q["question"])
            if llm.denied:
                if llm.denied.wait_s is None or llm.denied.wait_s > 600:
                    raise SystemExit(f"{q['id']}: {llm.denied} Run again later to resume.")
                time.sleep(llm.denied.wait_s + 0.5)
                continue
            attempts += llm.called
            requests_now += llm.called
            if not res["error"]:
                break
            print(f"{q['id']} attempt {attempts}: {res['error']}", flush=True)
            if attempts >= MAX_ATTEMPTS:
                raise SystemExit(f"{q['id']} failed {attempts} times; run again to resume.")
        for rc in res["retrieved_chunks"]:
            rc.pop("text", None)
        done[q["id"]] = {"qid": q["id"], "config": NAME, "provider": "groq", "attempts": attempts,
                         "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **res}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(done[q["id"]], ensure_ascii=False) + "\n")
        print(f"{q['id']} abstained={res['abstained']} usage={res.get('llm_usage')}", flush=True)
    rows = []
    for q in qs:
        r = done[q["id"]]
        u = r.get("llm_usage") or {}
        rows.append(score_answer(q, r) | {"generation_ms": r["generation_ms"], "prompt_tokens": u.get("prompt_tokens"),
                                          "output_tokens": u.get("output_tokens"),
                                          "n_sources_in_prompt": r.get("n_sources_in_prompt")})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"scores_{NAME}.csv", index=False)
    cfg = {"model": "mpnet", "chunk_size": 1000, "top_k": TOP_K, "filters": True, "mode": "dense", "temperature": 0.0}
    row = {"llm": "openai/gpt-oss-20b", "provider": "Groq", "date": max(r["answered_at"] for r in done.values())[:10],
           **summarise(NAME, cfg, df, False), "requests": sum(r["attempts"] for r in done.values()),
           "total_tokens": sum((r.get("llm_usage") or {}).get("total_tokens") or 0 for r in done.values())}
    pd.DataFrame([row]).to_csv(OUT / "groq_summary.csv", index=False)
    print(json.dumps(row, indent=1), f"\nrequests in this run: {requests_now}")


if __name__ == "__main__":
    main()
