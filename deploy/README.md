# Cloud demo (Streamlit Community Cloud)

| Tab | Live or recorded |
|---|---|
| Search the reports | Live search over 20 annual reports. No language model, no limit |
| Ask (live, Groq) | Live answers from `openai/gpt-oss-20b` via Groq, using the top 3 passages |
| Recorded benchmark answers | Saved `qwen2.5:7b` answers (run locally with Ollama); reference answers NEED HUMAN VERIFICATION |
| Results | Metrics from the saved result files. The Groq benchmark is listed separately |

The recorded 14/17 belongs to `qwen2.5:7b` with 5 passages, not to the live model. The live setup's own run
(2026-12-21, 17 answerable questions, reference answers NEED HUMAN VERIFICATION) scored 5/17 as saved and 7/17 after a
character clean-up that was added after that run (`scripts/run_groq_benchmark.py`). It abstained on all 3 unsupported
questions and on 8 answerable ones.

## Deploy
1. New app: this repository, branch `streamlit-cloud-demo`, main file `app/streamlit_app.py`.
2. Advanced settings: **Python 3.12** (the torch link in `app/requirements.txt` is for 3.12 only).
3. Secrets:
   ```toml
   CLOUD_DEMO = "1"
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "your-key-here"
   ```
   `CLOUD_DEMO` is required: without it the local app starts and finds no index. Without `GROQ_API_KEY`, everything
   except live answers works. Never commit a key.

## Limits (to stay on Groq's free plan)
300 characters per question; 5 live questions per visit; at most 8 requests and about 7,000 tokens per minute; at most
90 requests and about 180,000 tokens per UTC day. In practice that is about one live question a minute and 40 a day,
for all visitors together. Repeated questions are answered from memory. The counters are in memory, so an app restart
resets them; Groq's own limits still apply, and the app then shows a "try again" message.

The app sleeps after 12 idle hours. The first visit after that loads the embedding model again.

## Data
`deploy/bundle/` has the default chunk set (gzipped), its FAISS index, the chunk ids and a list of the 20 reports
(`sources.csv`). It is a verified copy: `python scripts/export_cloud_bundle.py --verify-only`. The text comes from the
banks' public annual reports and is shown as short, attributed excerpts for demonstration.

## Run it locally
```bash
CLOUD_DEMO=1 LLM_PROVIDER=groq .venv/bin/streamlit run app/streamlit_app.py   # GROQ_API_KEY in .env is optional
```
Without `CLOUD_DEMO=1` you get the normal local app with Ollama.
