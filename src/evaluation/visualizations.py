"""Presentation figures generated exclusively from a saved benchmark report."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .metrics import FAMILIES

COLORS = {"tfidf": "#2878A6", "bm25": "#D97732", "dense": "#299B83"}


def create_figures(report, output_dir, cutoff=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    ks = report["k_values"]
    cutoff = cutoff or (10 if 10 in ks else ks[-1])
    if cutoff not in ks:
        raise ValueError("Chosen cutoff was not evaluated")
    models = [m for m in report["models"] if m["status"] == "success"]
    unavailable = "; ".join(f"{m['model']}: {m['status']}" for m in report["models"] if m["status"] != "success")
    caption = (f"{report['dataset'].upper()} · {report['split']} · {report['evaluated_queries']} queries · {report['mode']}\n"
               "Binary relevance · macro query averages · AP denominator = all relevant docs")
    if unavailable:
        caption += "\n" + unavailable
    paths = []
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    def finish(fig, name):
        fig.text(0.5, 0.015, caption, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        if not models:
            fig.text(0.5, 0.5, "No successful model results", ha="center", fontsize=16)
        for ext in ("png", "svg"):
            path = output / f"{name}.{ext}"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            paths.append(path)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(FAMILIES))
    width = 0.8 / max(len(models), 1)
    for i, model in enumerate(models):
        ax.bar(x + (i - (len(models) - 1) / 2) * width,
               [model["metrics"][f"{m}@{cutoff}"] for m in FAMILIES], width,
               label=model["model"], color=COLORS[model["model"]])
    ax.set(xticks=x, xticklabels=FAMILIES, ylabel="Score", ylim=(0, 1), title=f"Baseline metrics @{cutoff}")
    if models:
        ax.legend()
    finish(fig, "metrics_comparison")
    for name, metrics in (("ndcg_at_k", ("nDCG",)), ("precision_recall", ("Precision", "Recall")),
                          ("map_mrr", ("MAP", "MRR"))):
        fig, axes = plt.subplots(1, len(metrics), figsize=(11, 5), squeeze=False)
        for ax, metric in zip(axes[0], metrics):
            for model in models:
                ax.plot(ks, [model["metrics"][f"{metric}@{k}"] for k in ks], marker="o",
                        label=model["model"], color=COLORS[model["model"]])
            ax.set(xlabel="Cutoff k (log scale)", ylabel=f"{metric}@k", title=f"{metric} by cutoff", ylim=(0, 1))
            ax.set_xscale("log")
            ax.set_xticks(ks, labels=ks)
            ax.grid(alpha=0.2)
            if models:
                ax.legend()
        finish(fig, name)
    fig, ax = plt.subplots(figsize=(10, 6))
    for model in models:
        x, y = model["query_latency_mean_ms"], model["metrics"][f"nDCG@{cutoff}"]
        ax.scatter(x, y, s=100, color=COLORS[model["model"]])
        ax.annotate(model["model"], (x, y), xytext=(7, 7), textcoords="offset points")
    ax.set(xlabel="Mean end-to-end query latency (ms; includes query encoding)", ylabel=f"nDCG@{cutoff}",
           title="Retrieval quality and query latency")
    finish(fig, "quality_latency")
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [m["model"] + ("\n(cached embeddings)" if m.get("embedding_cache_hit") else "") for m in models]
    ax.bar(labels, [m["initialization_seconds"] for m in models], color=[COLORS[m["model"]] for m in models])
    ax.set(ylabel="Initialization wall time (seconds)", title="Index / model preparation")
    finish(fig, "initialization_time")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default="outputs/baseline_eval.json")
    parser.add_argument("--output-dir", default="outputs/figures")
    parser.add_argument("--cutoff", type=int)
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    for path in create_figures(report, args.output_dir, args.cutoff):
        print(path)


if __name__ == "__main__":
    main()
