"""Per-query analysis of a saved benchmark report: significance, wins/losses, overlap.

Everything here reads a report produced by run_baselines; nothing re-runs retrieval
and nothing touches a retriever, so relevance judgments stay on the evaluation side.
"""
from itertools import combinations
import numpy as np

TIE_TOLERANCE = 1e-9


def paired_randomization_test(a, b, trials=10_000, seed=0):
    """Two-sided paired randomization (sign-flip) test on the mean per-query difference.

    The standard significance test for IR evaluation (Smucker, Allan & Carterette, 2007).
    Returns (mean difference a - b, p-value). Deterministic for a fixed seed.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if diff.ndim != 1 or diff.size == 0:
        raise ValueError("Need two equal-length, nonempty score lists")
    observed = abs(diff.mean())
    if not np.any(diff):
        return 0.0, 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(trials, diff.size))
    permuted = np.abs((signs * diff).mean(axis=1))
    # +1 smoothing: the observed assignment is one of the permutations.
    p_value = (np.count_nonzero(permuted >= observed - 1e-12) + 1) / (trials + 1)
    return float(diff.mean()), float(p_value)


def per_query_scores(model_row, metric, query_ids):
    per_query = model_row.get("per_query") or {}
    return [per_query.get(qid, {}).get(metric, 0.0) for qid in query_ids]


def successful(report):
    return [m for m in report["models"] if m["status"] == "success" and m.get("per_query")]


def significance_rows(report, metric="nDCG@10", trials=10_000):
    """Every pair of successful models: mean difference, p-value, wins / ties / losses."""
    ids = report["query_ids"]
    rows = []
    for left, right in combinations(successful(report), 2):
        a, b = per_query_scores(left, metric, ids), per_query_scores(right, metric, ids)
        mean_diff, p_value = paired_randomization_test(a, b, trials)
        diff = np.asarray(a) - np.asarray(b)
        rows.append({"a": left["model"], "b": right["model"], "metric": metric,
                     "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)), "mean_difference": mean_diff,
                     "p_value": p_value, "a_wins": int((diff > TIE_TOLERANCE).sum()),
                     "ties": int((np.abs(diff) <= TIE_TOLERANCE).sum()), "b_wins": int((diff < -TIE_TOLERANCE).sum())})
    return rows


def top_ids(model_row, qid, k):
    return [doc for doc, _ in (model_row.get("rankings") or {}).get(qid, [])[:k]]


def overlap_matrix(report, k=10):
    """Mean Jaccard similarity of top-k sets between every pair of models, over all queries."""
    models = [m for m in successful(report) if m.get("rankings")]
    names = [m["model"] for m in models]
    matrix = {a: {b: 0.0 for b in names} for a in names}
    ids = report["query_ids"]
    for left in models:
        for right in models:
            values = []
            for qid in ids:
                x, y = set(top_ids(left, qid, k)), set(top_ids(right, qid, k))
                values.append(len(x & y) / len(x | y) if x | y else 1.0)
            matrix[left["model"]][right["model"]] = float(np.mean(values)) if values else 0.0
    return matrix


def query_outcomes(report, metric="nDCG@10"):
    """One row per evaluated query with each model's score, for the query explorer."""
    models = successful(report)
    rows = []
    for qid in report["query_ids"]:
        row = {"query_id": qid}
        for model in models:
            row[model["model"]] = (model.get("per_query") or {}).get(qid, {}).get(metric, 0.0)
        rows.append(row)
    return rows


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0
