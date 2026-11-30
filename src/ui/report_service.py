"""Streamlit-independent reading of saved benchmark reports.

Page code never parses report JSON itself, so every table shown in the dashboard is
testable offline. Nothing here invents numbers: a model that failed or was skipped
keeps its status and error instead of receiving a zero score.
"""
import json
from pathlib import Path
import pandas as pd
from src.evaluation import analysis
from src.evaluation.metrics import FAMILIES

MODEL_LABELS = {"tfidf": "TF-IDF", "bm25": "BM25", "dense": "Dense", "hybrid_rrf": "Hybrid RRF",
                "hybrid_weighted": "Hybrid Weighted"}
REQUIRED_FIELDS = ("dataset", "split", "documents", "evaluated_queries", "k_values", "models", "mode")


def model_label(name):
    return MODEL_LABELS.get(name, name)


def load_report(output_dir, filename="baseline_eval.json"):
    """Return a validated report, or None when no benchmark has been run yet."""
    path = Path(output_dir) / filename
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"{path}: report must be a JSON object")
    missing = [field for field in REQUIRED_FIELDS if field not in report]
    if missing:
        raise ValueError(f"{path}: report is missing {', '.join(missing)}")
    if not report["k_values"]:
        raise ValueError(f"{path}: report has no evaluation cutoffs")
    return report


def successful_models(report):
    return [m for m in report["models"] if m["status"] == "success"]


def unavailable_models(report):
    """Models that produced no metrics, with the reason they could not be reported."""
    return [{"model": model_label(m["model"]), "status": m["status"], "reason": m["error"] or "unspecified"}
            for m in report["models"] if m["status"] != "success"]


def default_cutoff(report):
    ks = report["k_values"]
    return 10 if 10 in ks else ks[-1]


def metrics_table(report, cutoff):
    """One row per successful model, one column per metric family at a single cutoff."""
    if cutoff not in report["k_values"]:
        raise ValueError(f"Cutoff {cutoff} was not evaluated; available: {report['k_values']}")
    rows = {model_label(m["model"]): {family: m["metrics"][f"{family}@{cutoff}"] for family in FAMILIES}
            for m in successful_models(report)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Model")


def curve_table(report, family):
    """A metric family across every evaluated cutoff, indexed by k for line charts."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown metric family {family!r}; expected one of {FAMILIES}")
    frame = pd.DataFrame(
        {model_label(m["model"]): [m["metrics"][f"{family}@{k}"] for k in report["k_values"]]
         for m in successful_models(report)},
        index=pd.Index(report["k_values"], name="k"),
    )
    return frame


def timing_table(report):
    """Separates index preparation from query-time cost; both are measured, never mixed."""
    rows = {}
    for model in successful_models(report):
        rows[model_label(model["model"])] = {
            "Initialization (s)": model["initialization_seconds"],
            "Cached embeddings": bool(model.get("embedding_cache_hit")),
            "Mean latency (ms)": model["query_latency_mean_ms"],
            "Median latency (ms)": model["query_latency_median_ms"],
            "p95 latency (ms)": model["query_latency_p95_ms"],
            "Total retrieval (s)": model["retrieval_seconds"],
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Model")


def full_metrics_table(report):
    """Every family at every cutoff, for the detailed table and CSV-style inspection."""
    rows = {}
    for model in successful_models(report):
        rows[model_label(model["model"])] = {
            f"{family}@{k}": model["metrics"][f"{family}@{k}"]
            for family in FAMILIES for k in report["k_values"]
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Model")


def run_configuration(report):
    """Provenance a reader needs to trust or reproduce the numbers."""
    environment = report.get("environment", {})
    return {
        "Dataset": report["dataset"],
        "Split": report["split"],
        "Mode": report["mode"],
        "Documents": report["documents"],
        "Evaluated queries": report["evaluated_queries"],
        "Available evaluable queries": report.get("available_evaluable_queries"),
        "Cutoffs": report["k_values"],
        "Created (UTC)": report.get("created_at_utc"),
        "Corpus SHA-256": report.get("corpus_sha256"),
        "Queries SHA-256": report.get("queries_sha256"),
        "Qrels SHA-256": report.get("qrels_sha256"),
        "Metric policy": report.get("metric_policy"),
        "Timing definition": report.get("timing_definition"),
        "Python": environment.get("python"),
        "Platform": environment.get("platform"),
        "CPU": environment.get("hardware", {}).get("cpu_model"),
        "Logical CPUs": environment.get("logical_cpus"),
    }


def model_cards(report):
    """Per-model identity: checkpoint, preprocessing and hyperparameters as recorded."""
    return [{"model": model_label(m["model"]), "status": m["status"], "checkpoint": m.get("checkpoint"),
             "revision": m.get("resolved_revision") or m.get("revision"),
             "device": m.get("actual_device"), "dimensions": m.get("embedding_dimensions"),
             "preprocessing": m.get("preprocessing"), "hyperparameters": m.get("hyperparameters")}
            for m in report["models"]]


# ----------------------------------------------------------------------------- analysis views
def headline(report, cutoff=None):
    """Best model by nDCG@cutoff and relative gains; computed, never hard-coded."""
    cutoff = cutoff or default_cutoff(report)
    key = f"nDCG@{cutoff}"
    scores = {m["model"]: m["metrics"][key] for m in successful_models(report)}
    if not scores:
        return None
    best = max(scores, key=scores.get)

    def gain(over):
        return (scores[best] / scores[over] - 1) if scores.get(over) else None

    return {"metric": key, "scores": scores, "best": best, "best_score": scores[best],
            "gain_over": {name: gain(name) for name in scores if name != best}}


def significance_table(report, metric="nDCG@10", trials=10_000):
    """Paired randomization tests between every pair of models, with Bonferroni flags."""
    rows = analysis.significance_rows(report, metric, trials)
    if not rows:
        return pd.DataFrame()
    pairs = len(rows)
    frame = pd.DataFrame([{
        "Comparison": f"{model_label(r['a'])} vs {model_label(r['b'])}",
        "A": model_label(r["a"]), "B": model_label(r["b"]),
        f"A {metric}": r["mean_a"], f"B {metric}": r["mean_b"], "Δ (A − B)": r["mean_difference"],
        "Relative Δ": (r["mean_a"] / r["mean_b"] - 1) if r["mean_b"] else None,
        "p-value": r["p_value"], "A wins": r["a_wins"], "Ties": r["ties"], "B wins": r["b_wins"],
        "Significant (p < 0.05)": r["p_value"] < 0.05,
        f"Bonferroni (p < {0.05 / pairs:.3g})": r["p_value"] < 0.05 / pairs,
    } for r in rows])
    return frame


def overlap_table(report, k=10):
    matrix = analysis.overlap_matrix(report, k)
    frame = pd.DataFrame(matrix).rename(index=model_label, columns=model_label)
    return frame.loc[frame.columns]


def outcomes_table(report, metric="nDCG@10"):
    frame = pd.DataFrame(analysis.query_outcomes(report, metric))
    if frame.empty:
        return frame
    return frame.set_index("query_id").rename(columns=model_label)


def find_fusion_tuning(output_dir, filename="fusion_tuning_dev.json"):
    for path in (Path(output_dir) / filename, Path(output_dir).parent / filename):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def fusion_curves(tuning):
    """(weighted frame indexed by alpha, rrf frame indexed by k) of dev nDCG@10 and Recall@100."""
    metric = tuning.get("selection_metric", "nDCG@10")
    weighted = pd.DataFrame([{"alpha": r["alpha"], metric: r["metrics"][metric],
                              "Recall@100": r["metrics"].get("Recall@100")} for r in tuning["weighted_grid"]])
    rrf = pd.DataFrame([{"rrf_k": r["rrf_k"], metric: r["metrics"][metric],
                         "Recall@100": r["metrics"].get("Recall@100")} for r in tuning["rrf_grid"]])
    return weighted, rrf


def per_query_rankings(report, model, query_id, k=10):
    for row in successful_models(report):
        if row["model"] == model:
            return [(doc, float(score)) for doc, score in (row.get("rankings") or {}).get(query_id, [])[:k]]
    return []
