"""Re-apply post-processing and the deterministic scorer to stored answers without regenerating them.

Citations and number checks are rebuilt from the stored answer text with the CURRENT parser
(`bankrag.pipeline.postprocess_answer`), using the chunk ids that were shown to the LLM (reloaded from
data/processed/chunks). Used after (a) the benchmark revision v2 and (b) the citation-parser fix.
LLM-judge verdicts are carried over unchanged (the judge saw the v1 reference answers).
Stored answer files are rewritten with the rebuilt citations/number checks; the answer text is untouched.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from bankrag.answer_eval import score_answer  # noqa: E402
from bankrag.benchmark import load_questions  # noqa: E402
from bankrag.chunking import read_chunks_jsonl  # noqa: E402
from bankrag.config import PROCESSED_DIR, RESULTS_DIR  # noqa: E402
from bankrag.index import SearchHit  # noqa: E402
from bankrag.pipeline import postprocess_answer  # noqa: E402
from run_answer_eval import summarise  # noqa: E402

if __name__ == "__main__":
    qs = {q["id"]: q for q in load_questions()}
    out = RESULTS_DIR / "answers"
    old_summary = pd.read_csv(out / "summary.csv")
    rows = []
    for _, cfg_row in old_summary.iterrows():
        name = cfg_row["config"]
        old = pd.read_csv(out / f"scores_{name}.csv").set_index("qid")
        mk = cfg_row["model"]
        chunks = {c.chunk_id: c for c in read_chunks_jsonl(
            PROCESSED_DIR / "chunks" / f"{mk}_c{cfg_row['chunk_size']}.jsonl")}
        scores, rewritten = [], []
        for line in open(out / f"{name}.jsonl"):
            res = json.loads(line)
            if res.get("abstention_reason") != "requested_document_not_in_corpus" and not res.get("error"):
                n = res["n_sources_in_prompt"]
                used = [SearchHit(chunks[rc["chunk_id"]], rc["score"], rc["rank"]) for rc in res["retrieved_chunks"][:n]]
                post = postprocess_answer(res["answer"], used)
                post.pop("answer")
                keep = [w for w in res["warnings"] if "context window" in w]
                res |= post
                res["warnings"] = keep + post["warnings"]
            rewritten.append(res)
            sc = score_answer(qs[res["qid"]], res)
            for col in ("generation_ms", "prompt_tokens", "n_sources_in_prompt", "judge_verdict", "judge_reason"):
                if col in old.columns:
                    sc[col] = old.loc[res["qid"], col]
            scores.append(sc)
        with open(out / f"{name}.jsonl", "w") as f:
            for res in rewritten:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
        df = pd.DataFrame(scores)
        df.to_csv(out / f"scores_{name}.csv", index=False)
        cfg = {"model": cfg_row["model"], "chunk_size": cfg_row["chunk_size"], "top_k": cfg_row["top_k"],
               "filters": cfg_row["filters"] == "on", "mode": cfg_row["mode"], "temperature": cfg_row["temperature"]}
        rows.append(summarise(name, cfg, df, "judge_verdict" in df.columns))
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(rows)[["config", "factual_correct_rate", "number_match_rate", "citation_page_match_rate",
                              "over_abstention_rate", "correct_abstention_rate", "judge_correct_rate"]].to_string())
