"""Plots from MEASURED results only (results/*.csv). Writes interactive HTML + static PNG to results/plots/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402

from bankrag.config import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "plots"
# Reference categorical palette, first three slots (validated all-pairs): blue, orange, aqua.
SIZE_COLORS = {"250": "#2a78d6", "500": "#eb6834", "1000": "#1baf7a"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
LAYOUT = dict(template="simple_white", font=dict(family="Helvetica, Arial", size=13, color="#0b0b0b"),
              paper_bgcolor="#fcfcfb", plot_bgcolor="#fcfcfb", bargap=0.25, bargroupgap=0.08,
              legend=dict(orientation="h", y=-0.18, title=None))


def save(fig, name, width=1000, height=520):
    fig.update_layout(**LAYOUT)
    fig.update_yaxes(gridcolor="#e6e5e0", showgrid=True, zeroline=False)
    fig.update_traces(marker_line_color="#fcfcfb", marker_line_width=2, selector=dict(type="bar"))
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    try:
        fig.write_image(OUT / f"{name}.png", width=width, height=height, scale=2)
    except Exception as e:  # kaleido missing -> HTML only
        print(f"PNG export failed for {name}: {e}")
    print("wrote", name)


def retrieval_plots():
    p = RESULTS_DIR / "retrieval" / "summary.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df["chunk"] = df.chunk_size.astype(str)
    df["filters"] = "filters " + df.filters
    for metric, label in [("hit_rate_passage", "Hit Rate@K (passage-level)"),
                          ("mrr_passage", "MRR@K (passage-level)"),
                          ("hit_rate_page", "Hit Rate@K (page-level)")]:
        fig = px.bar(df, x="k", y=metric, color="chunk", barmode="group", facet_row="filters", facet_col="model",
                     color_discrete_map=SIZE_COLORS, category_orders={"chunk": ["250", "500", "1000"], "k": [3, 5, 10]},
                     labels={metric: label, "k": "top-k", "chunk": "chunk size (tokens)"},
                     hover_data={"n_questions": True, metric: ":.3f"},
                     title=f"{label} — 17 answerable benchmark questions (measured)")
        fig.update_xaxes(type="category")
        fig.update_yaxes(range=[0, 1.05])
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        save(fig, f"retrieval_{metric}", height=650)
    lat = df[df.k == 10].copy()
    lat["config"] = lat.model + " c" + lat.chunk
    fig = px.bar(lat, x="config", y="latency_mean_ms", color="filters", barmode="group",
                 color_discrete_sequence=SERIES[:2],
                 labels={"latency_mean_ms": "mean retrieval latency (ms): query embedding + FAISS search",
                         "config": ""},
                 hover_data={"embed_mean_ms": ":.2f", "search_mean_ms": ":.3f", "latency_p95_ms": ":.2f"},
                 title="Retrieval latency per query (median of 3 runs per question, k=10, Apple MPS)")
    save(fig, "retrieval_latency")


def index_plots():
    p = RESULTS_DIR / "index_stats.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df["chunk"] = df.chunk_size.astype(str)
    df["model_short"] = df.chunk_set.str.split("_").str[0]
    fig = px.bar(df, x="model_short", y="corpus_token_share_embedded", color="chunk", barmode="group",
                 color_discrete_map=SIZE_COLORS, category_orders={"chunk": ["250", "500", "1000"]},
                 text=df.corpus_token_share_embedded.map(lambda v: f"{v:.0%}"),
                 labels={"corpus_token_share_embedded": "share of chunk tokens actually embedded",
                         "model_short": "embedding model (input limit: MiniLM 256, MPNet 384 tokens)",
                         "chunk": "chunk size (tokens)"},
                 title="How much of each chunk the embedding model actually reads (rest is truncated)")
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
    save(fig, "embedded_fraction")
    fig = px.bar(df, x="model_short", y="embedding_seconds", color="chunk", barmode="group",
                 color_discrete_map=SIZE_COLORS, category_orders={"chunk": ["250", "500", "1000"]},
                 labels={"embedding_seconds": "embedding time for full corpus (s)", "model_short": "embedding model",
                         "chunk": "chunk size (tokens)"},
                 hover_data={"n_chunks": True, "index_mb": True},
                 title="Indexing cost: time to embed all chunks (Apple MPS, batch 64)")
    save(fig, "embedding_time")


def answer_plots():
    p = RESULTS_DIR / "answers" / "summary.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    metrics = {"factual_correct_rate": "factually correct (deterministic)",
               "citation_page_match_rate": "cites a gold page",
               "unit_match_rate": "unit stated",
               "correct_abstention_rate": "abstains on unsupported",
               "over_abstention_rate": "abstains on answerable (bad)"}
    if "judge_correct_rate" in df:
        metrics["judge_correct_rate"] = "LLM-judge 'correct' (qwen2.5:7b)"
    long = df.melt(id_vars=["config"], value_vars=[m for m in metrics if m in df], var_name="metric", value_name="rate")
    long["metric"] = long.metric.map(metrics)
    fig = px.bar(long, x="metric", y="rate", color="config", barmode="group", color_discrete_sequence=SERIES,
                 labels={"rate": "rate", "metric": ""}, hover_data={"rate": ":.2f"},
                 title="Answer quality per configuration (17 answerable + 3 unsupported questions, measured)")
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    save(fig, "answer_quality", width=1100)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    index_plots()
    retrieval_plots()
    answer_plots()
