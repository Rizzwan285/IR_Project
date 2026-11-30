"""Presentation figures generated exclusively from a saved benchmark report."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .metrics import FAMILIES

# Validated categorical palette, fixed order; identical to src/ui/theme.py.
COLORS = {"tfidf": "#257de0", "bm25": "#f47230", "dense": "#00b894", "hybrid_rrf": "#6a4ce2",
          "hybrid_weighted": "#e24d8b"}
LABELS = {"tfidf": "TF-IDF", "bm25": "BM25", "dense": "Dense (MiniLM)", "hybrid_rrf": "Hybrid RRF",
          "hybrid_weighted": "Hybrid Weighted"}


def label(name):
    return LABELS.get(name, name)


def create_figures(report, output_dir, cutoff=None, tuning=None):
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
               label=label(model["model"]), color=COLORS[model["model"]], edgecolor="white", linewidth=1)
    ax.set(xticks=x, xticklabels=FAMILIES, ylabel="Score", ylim=(0, 1), title=f"Retrieval metrics @{cutoff}")
    if models:
        ax.legend()
    finish(fig, "metrics_comparison")
    for name, metrics in (("ndcg_at_k", ("nDCG",)), ("precision_recall", ("Precision", "Recall")),
                          ("map_mrr", ("MAP", "MRR"))):
        fig, axes = plt.subplots(1, len(metrics), figsize=(11, 5), squeeze=False)
        for ax, metric in zip(axes[0], metrics):
            for model in models:
                ax.plot(ks, [model["metrics"][f"{metric}@{k}"] for k in ks], marker="o", linewidth=2,
                        label=label(model["model"]), color=COLORS[model["model"]])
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
        ax.scatter(x, y, s=140, color=COLORS[model["model"]], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(label(model["model"]), (x, y), xytext=(8, 8), textcoords="offset points")
    ax.set(xlabel="Mean end-to-end query latency (ms, log scale; includes query encoding)", ylabel=f"nDCG@{cutoff}",
           title="Retrieval quality and query latency", ylim=(0, None))
    if models:
        ax.set_xscale("log")
    ax.grid(alpha=0.2)
    finish(fig, "quality_latency")
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [label(m["model"]) + ("\n(cached embeddings)" if m.get("embedding_cache_hit") else "") for m in models]
    ax.bar(labels, [m["initialization_seconds"] for m in models], color=[COLORS[m["model"]] for m in models])
    ax.set(ylabel="Initialization wall time (seconds)", title="Index / model preparation")
    finish(fig, "initialization_time")

    ranked = [m for m in models if m.get("rankings")]
    if len(ranked) >= 2:
        from .analysis import overlap_matrix
        matrix = overlap_matrix({**report, "models": ranked}, 10)
        names = [m["model"] for m in ranked]
        values = np.array([[matrix[a][b] for b in names] for a in names])
        fig, ax = plt.subplots(figsize=(8.5, 7))
        image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), [label(n) for n in names], rotation=25, ha="right")
        ax.set_yticks(range(len(names)), [label(n) for n in names])
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                        color="white" if values[i, j] > 0.5 else "#13293D", fontsize=11)
        ax.set_title("Top-10 agreement between models (mean Jaccard over queries)")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        finish(fig, "agreement_overlap")

    if tuning:
        metric = tuning["selection_metric"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        refs = tuning["dev_baselines"]
        grids = ((axes[0], tuning["weighted_grid"], "alpha", "BM25 weight α (weighted fusion)",
                  tuning["chosen"]["hybrid_alpha"], "hybrid_weighted"),
                 (axes[1], tuning["rrf_grid"], "rrf_k", "RRF constant k", tuning["chosen"]["rrf_k"], "hybrid_rrf"))
        for ax, grid, key, title, chosen, name in grids:
            xs = [row[key] for row in grid]
            ys = [row["metrics"][metric] for row in grid]
            ax.plot(xs, ys, marker="o", linewidth=2, color=COLORS[name], label=label(name))
            for ref in ("dense", "bm25"):
                ax.axhline(refs[ref][metric], color=COLORS[ref], linewidth=1.4, label=f"{label(ref)} alone")
            ax.scatter([chosen], [ys[xs.index(chosen)]], s=160, marker="D", color="#13293D", zorder=4,
                       label=f"chosen: {chosen}")
            if key == "rrf_k":
                ax.set_xscale("log")
            ax.set(xlabel=title, ylabel=f"dev {metric}", title=f"{title} — dev split")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=9)
        fig.text(0.5, 0.015, f"Tuned on {tuning['split']} ({tuning['evaluated_queries']} queries); "
                 "test judgments never used. Selected settings frozen before the test run.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        for ext in ("png", "svg"):
            path = output / f"fusion_tuning_dev.{ext}"
            fig.savefig(path, dpi=200, bbox_inches="tight")
            paths.append(path)
        plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default="outputs/baseline_eval.json")
    parser.add_argument("--output-dir", default="outputs/figures")
    parser.add_argument("--cutoff", type=int)
    parser.add_argument("--tuning", default="outputs/fusion_tuning_dev.json",
                        help="Dev-split fusion sweep to plot, if present")
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    tuning_path = Path(args.tuning)
    tuning = json.loads(tuning_path.read_text(encoding="utf-8")) if tuning_path.exists() else None
    for path in create_figures(report, args.output_dir, args.cutoff, tuning):
        print(path)


if __name__ == "__main__":
    main()
