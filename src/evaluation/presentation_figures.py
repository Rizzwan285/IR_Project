"""Slide-ready PNG/SVG figures of the presentation-branch experiments, from saved JSON only.

    python -m src.evaluation.presentation_figures      # writes outputs/presentation/figures/

These are fallbacks for slides or a report; the app draws the same data interactively.
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from config import PRESENTATION_DIR
from .visualizations import COLORS, LABELS

ORDER = ("tfidf", "bm25", "dense", "hybrid_rrf", "hybrid_weighted")


def load(folder, name):
    path = Path(folder) / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save(fig, folder, name, paths):
    for ext in ("png", "svg"):
        path = Path(folder) / f"{name}.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)


def create(source=PRESENTATION_DIR, output=None):
    output = Path(output or Path(source) / "figures")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    paths = []

    grid = load(source, "bm25_grid_dev.json")
    if grid:
        k1s, bs = grid["k1_values"], grid["b_values"]
        values = np.array([[next(r["metrics"]["nDCG@10"] for r in grid["grid"] if r["k1"] == k1 and r["b"] == b)
                            for b in bs] for k1 in k1s])
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        image = ax.imshow(values, cmap="Blues", origin="lower", aspect="auto")
        ax.set(xticks=range(len(bs)), xticklabels=bs, yticks=range(len(k1s)), yticklabels=k1s, xlabel="b",
               ylabel="k1", title="BM25 dev nDCG@10 (stopwords + stemming)")
        for i in range(len(k1s)):
            for j in range(len(bs)):
                ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=10,
                        color="white" if values[i, j] > values.mean() else "#1F2A33")
        for point, colour, style in ((grid["original"], "#5B6872", "--"), (grid["best"], "#C0392B", "-")):
            i, j = k1s.index(point["k1"]), bs.index(point["b"])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=colour, lw=2.5, ls=style))
        fig.colorbar(image, ax=ax, fraction=0.046)
        ax.text(0, -0.16, "Red: selected on dev. Dashed: original library defaults.", transform=ax.transAxes, fontsize=9)
        save(fig, output, "bm25_grid_dev", paths)

    ablation = load(source, "preprocessing_ablation_dev_k1_1.5_b_0.75.json")
    if ablation:
        names = list(ablation["configurations"])
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(10, 5))
        for offset, model in ((-0.2, "tfidf"), (0.2, "bm25")):
            ax.bar(x + offset, [ablation["configurations"][n][model]["nDCG@10"] for n in names], 0.4,
                   color=COLORS[model], label=LABELS[model])
        ax.set(xticks=x, xticklabels=[n.replace("+", "\n+ ") for n in names], ylabel="dev nDCG@10",
               title="Preprocessing ablation (dev, k1 = 1.5, b = 0.75)")
        ax.legend()
        save(fig, output, "preprocessing_ablation_dev", paths)

    tuning = load(source, "fusion_tuning_dev.json")
    if tuning and "depths" in tuning:
        chosen = tuning["chosen"]
        block = tuning["depths"][str(chosen["fusion_candidate_k"])]
        single = tuning["dev_single_models"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, key, rows, name, title in ((axes[0], "alpha", block["weighted_grid"], "hybrid_weighted", "BM25 weight alpha"),
                                           (axes[1], "rrf_k", block["rrf_grid"], "hybrid_rrf", "RRF constant k (log)")):
            xs, ys = [r[key] for r in rows], [r["metrics"]["nDCG@10"] for r in rows]
            ax.plot(xs, ys, marker="o", color=COLORS[name], label=LABELS[name])
            for ref in ("dense", "bm25"):
                ax.axhline(single[ref]["nDCG@10"], color=COLORS[ref], ls="--", lw=1.4, label=f"{LABELS[ref]} alone")
            pick = chosen["hybrid_alpha" if key == "alpha" else "rrf_k"]
            ax.scatter([pick], [ys[xs.index(pick)]], marker="D", s=120, color="#C0392B", zorder=4, label=f"selected: {pick}")
            if key == "rrf_k":
                ax.set_xscale("log")
            ax.set(xlabel=title, ylabel="dev nDCG@10")
            ax.legend(fontsize=9)
        fig.suptitle(f"Fusion tuning on dev ({chosen['fusion_candidate_k']} candidates per model)")
        save(fig, output, "fusion_tuning_dev", paths)

        depths = sorted(int(d) for d in tuning["depths"])
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for method, key in (("hybrid_weighted", "best_weighted"), ("hybrid_rrf", "best_rrf")):
            ax.plot(depths, [tuning["depths"][str(d)][key]["metrics"]["nDCG@10"] for d in depths], marker="o",
                    color=COLORS[method], label=LABELS[method])
        ax.set(xscale="log", xticks=depths, xticklabels=depths, xlabel="candidates per component",
               ylabel="best dev nDCG@10", title="Candidate depth (dev)")
        ax.legend()
        save(fig, output, "candidate_depth_dev", paths)

    analysis = load(source, "analysis_test.json")
    if analysis:
        boot = analysis["bootstrap"]
        names = sorted(boot, key=lambda m: boot[m]["mean"])
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for i, m in enumerate(names):
            ax.plot([boot[m]["low"], boot[m]["high"]], [i, i], color=COLORS[m], lw=4)
            ax.scatter([boot[m]["mean"]], [i], color="#1F2A33", zorder=3)
            ax.text(boot[m]["high"] + 0.004, i, f"{boot[m]['mean']:.3f}", va="center", fontsize=10)
        ax.set(yticks=range(len(names)), yticklabels=[LABELS[m] for m in names],
               xlabel="test nDCG@10 with 95% bootstrap interval", title="Final results (648 test questions)")
        save(fig, output, "final_ndcg_ci_test", paths)

        if analysis.get("original_vs_final"):
            x = np.arange(len(ORDER))
            fig, ax = plt.subplots(figsize=(9, 4.5))
            for offset, which, alpha in ((-0.2, "original", 0.45), (0.2, "final", 1.0)):
                ax.bar(x + offset, [analysis["original_vs_final"][m]["nDCG@10"][which] for m in ORDER], 0.4,
                       color=[COLORS[m] for m in ORDER], alpha=alpha, label=f"{which} settings")
            ax.set(xticks=x, xticklabels=[LABELS[m] for m in ORDER], ylabel="test nDCG@10",
                   title="Original versus dev-tuned settings")
            ax.legend()
            save(fig, output, "original_vs_final_test", paths)

        fail = analysis["failures"]["per_model"]
        fig, ax = plt.subplots(figsize=(9, 4))
        left = np.zeros(len(ORDER))
        for key, colour, label in (("success", "#1E7B45", "relevant in top 10"),
                                   ("ranking", "#D9A93B", "ranking failure (11 to 100)"),
                                   ("candidate", "#C0392B", "retrieval failure (not in top 100)")):
            values = np.array([fail[m][key] for m in ORDER])
            ax.barh([LABELS[m] for m in ORDER], values, left=left, color=colour, label=label)
            left += values
        ax.set(xlabel="test questions", title="Where each model fails")
        ax.legend(fontsize=9, loc="lower right")
        save(fig, output, "failure_types_test", paths)

    latency = load(source, "latency_test.json")
    if latency:
        names = [m for m in ORDER if m in latency["models"]]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh([LABELS[m] for m in names], [latency["models"][m]["mean_ms"] for m in names],
                color=[COLORS[m] for m in names])
        for i, m in enumerate(names):
            ax.text(latency["models"][m]["mean_ms"] + 0.5, i, f"{latency['models'][m]['mean_ms']:.1f} ms", va="center")
        ax.set(xlabel="mean query latency (ms), warmed up", title="Query latency on this laptop (top 100)")
        save(fig, output, "latency_test", paths)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(PRESENTATION_DIR))
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    for path in create(args.source, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
