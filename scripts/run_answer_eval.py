"""Generate answers for all benchmark questions under one or more configurations and score them.

Config syntax:  <model>:<chunk_size>:<top_k>:<filters on|off>:<mode dense|bm25|hybrid>[:<temperature>]
Example:        python scripts/run_answer_eval.py --configs mpnet:500:5:on:hybrid minilm:250:5:on:dense --judge

Outputs (committed; retrieved passage TEXT is not stored, only ids/pages/scores):
  results/answers/<config>.jsonl      raw pipeline outputs per question
  results/answers/scores_<config>.csv deterministic (+ judge) scores
  results/answers/summary.csv         one row per configuration
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from bankrag.answer_eval import llm_judge, score_answer  # noqa: E402
from bankrag.benchmark import load_questions  # noqa: E402
from bankrag.config import EMBEDDING_MODELS, RESULTS_DIR, Settings  # noqa: E402
from bankrag.llm import OllamaClient  # noqa: E402
from bankrag.pipeline import PipelineConfig, RAGPipeline  # noqa: E402
from bankrag.retrieval import Retriever  # noqa: E402


def parse_config(s: str) -> dict:
    parts = s.split(":")
    return {"model": parts[0], "chunk_size": int(parts[1]), "top_k": int(parts[2]), "filters": parts[3] == "on",
            "mode": parts[4] if len(parts) > 4 else "dense",
            "temperature": float(parts[5]) if len(parts) > 5 else 0.0, "name": s.replace(":", "_")}


def summarise(name: str, cfg: dict, df: pd.DataFrame, judge: bool) -> dict:
    ans = df[df.answerable]
    una = df[~df.answerable]
    row = {
        "config": name, "model": cfg["model"], "chunk_size": cfg["chunk_size"], "top_k": cfg["top_k"],
        "filters": "on" if cfg["filters"] else "off", "mode": cfg["mode"], "temperature": cfg["temperature"],
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "factual_correct_rate": round(ans.factual_correct.mean(), 4),
        "number_match_rate": round(ans.number_match.dropna().astype(float).mean(), 4),
        "unit_match_rate": round(ans.unit_match.dropna().astype(float).mean(), 4),
        "citation_page_match_rate": round(ans.citation_page_match.astype(float).mean(), 4),
        "citation_doc_match_rate": round(ans.citation_doc_match.astype(float).mean(), 4),
        "over_abstention_rate": round(ans.over_abstention.astype(float).mean(), 4),
        "correct_abstention_rate": round(una.correct_abstention.astype(float).mean(), 4) if len(una) else None,
        "answers_with_unsupported_numbers": int((df.n_unsupported_numbers > 0).sum()),
        "mean_generation_s": round(df.generation_ms.mean() / 1000, 1),
        "errors": int(df.error.notna().sum()),
        "max_prompt_tokens": int(df.prompt_tokens.max()) if df.prompt_tokens.notna().any() else None,
    }
    if judge:
        j = ans.judge_verdict.value_counts().to_dict()
        row |= {f"judge_{k}": int(v) for k, v in j.items()}
        row["judge_correct_rate"] = round((ans.judge_verdict == "correct").mean(), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--judge", action="store_true", help="also grade with the local LLM (disclosed as LLM-judged)")
    ap.add_argument("--questions", nargs="*", help="subset of question ids")
    args = ap.parse_args()
    qs = load_questions()
    if args.questions:
        qs = [q for q in qs if q["id"] in args.questions]
    out_dir = RESULTS_DIR / "answers"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings()
    summary_path = out_dir / "summary.csv"
    summaries = pd.read_csv(summary_path).to_dict("records") if summary_path.exists() else []
    judge_llm = OllamaClient(settings, temperature=0.0) if args.judge else None
    for cs in args.configs:
        cfg = parse_config(cs)
        retr = Retriever.from_disk(EMBEDDING_MODELS.get(cfg["model"], cfg["model"]), cfg["chunk_size"])
        pipe = RAGPipeline(retr, OllamaClient(settings, temperature=cfg["temperature"]),
                           PipelineConfig(top_k=cfg["top_k"], use_filters=cfg["filters"], mode=cfg["mode"]))
        rows, raw_path = [], out_dir / f"{cfg['name']}.jsonl"
        with open(raw_path, "w") as f:
            for q in qs:
                t0 = time.perf_counter()
                res = pipe.answer(q["question"])
                res["wall_s"] = round(time.perf_counter() - t0, 2)
                for rc in res["retrieved_chunks"]:
                    rc.pop("text", None)  # do not store extracted report text in results
                sc = score_answer(q, res)
                sc["generation_ms"] = res["generation_ms"]
                sc["prompt_tokens"] = (res.get("llm_usage") or {}).get("prompt_tokens")
                sc["n_sources_in_prompt"] = res.get("n_sources_in_prompt")
                if judge_llm and q["answerable"]:
                    sc |= llm_judge(judge_llm, q, res["answer"])
                elif args.judge:
                    sc |= {"judge_verdict": "n/a (unanswerable; scored by abstention)", "judge_reason": ""}
                rows.append(sc)
                f.write(json.dumps({"qid": q["id"], "config": cfg["name"], **res}, ensure_ascii=False) + "\n")
                print(f"{cfg['name']} {q['id']} abst={res['abstained']} correct={sc['factual_correct']} "
                      f"cite_page={sc['citation_page_match']} {res['wall_s']}s", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"scores_{cfg['name']}.csv", index=False)
        summaries = [s for s in summaries if s["config"] != cfg["name"]] + [summarise(cfg["name"], cfg, df, args.judge)]
        pd.DataFrame(summaries).to_csv(summary_path, index=False)
    print(pd.DataFrame(summaries).to_string())


if __name__ == "__main__":
    main()
