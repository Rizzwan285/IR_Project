"""Binary macro metrics; standard measures use pytrec_eval, F1/MRR use ranks."""
import math
import statistics
from src.base_models.utils import validate_k

FAMILIES = ("Precision", "Recall", "F1", "MRR", "MAP", "nDCG")


def validate_cutoffs(k_values):
    if not k_values:
        raise ValueError("At least one cutoff is required")
    for k in k_values:
        validate_k(k)
    return sorted(set(k_values))


def eligible_qrels(qrels):
    eligible, excluded = {}, []
    for qid, rels in qrels.items():
        if not isinstance(qid, str) or not isinstance(rels, dict):
            raise ValueError("qrels must map string query IDs to judgment dictionaries")
        if any(not isinstance(d, str) or type(r) is not int or r not in (0, 1) for d, r in rels.items()):
            raise ValueError("Judgments require string document IDs and integer binary relevance")
        if any(rels.values()):
            eligible[qid] = rels
        else:
            excluded.append(qid)
    if not eligible:
        raise ValueError("No queries with positive relevance judgments")
    return eligible, sorted(excluded)


def evaluate_rankings(qrels, rankings, k_values=(1, 3, 5, 10, 20, 100)):
    """Return (macro metrics, per-query metrics, excluded query IDs).

    Missing rankings count as zero. Empty/nonpositive qrels are excluded, malformed
    qrels raise. AP@k divides by ALL relevant documents, matching trec_eval map_cut.
    Rank-only surrogate scores preserve the retriever's deterministic tie order in
    pytrec_eval; original scores are retained in runfiles. IDs are never filtered.
    """
    import pytrec_eval
    ks = validate_cutoffs(k_values)
    judged, excluded = eligible_qrels(qrels)
    measures = {f"{metric}." + ",".join(map(str, ks)) for metric in ("P", "recall", "map_cut", "ndcg_cut")}
    run = {}
    for qid in judged:
        hits = rankings.get(qid, [])
        ids = [d for d, _ in hits]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate retrieved document for query {qid}")
        if any(not isinstance(d, str) or not math.isfinite(s) for d, s in hits):
            raise ValueError("Rankings require string IDs and finite scores")
        if list(hits) != sorted(hits, key=lambda hit: (-hit[1], hit[0])):
            raise ValueError("Rankings must follow descending score, ascending ID order")
        run[qid] = {d: float(len(ids) - i) for i, d in enumerate(ids)}
    standard = pytrec_eval.RelevanceEvaluator(judged, measures).evaluate(run)
    per_query = {}
    for qid, rels in judged.items():
        row = {}
        ids = list(run[qid])
        for k in ks:
            raw = standard.get(qid, {})
            p, r = raw.get(f"P_{k}", 0.0), raw.get(f"recall_{k}", 0.0)
            first = next((i for i, d in enumerate(ids[:k], 1) if rels.get(d, 0) > 0), None)
            row.update({f"Precision@{k}": p, f"Recall@{k}": r,
                        f"F1@{k}": 2 * p * r / (p + r) if p + r else 0.0,
                        f"MRR@{k}": 1.0 / first if first else 0.0,
                        f"MAP@{k}": raw.get(f"map_cut_{k}", 0.0),
                        f"nDCG@{k}": raw.get(f"ndcg_cut_{k}", 0.0)})
        per_query[qid] = row
    macro = {key: statistics.mean(row[key] for row in per_query.values()) for key in next(iter(per_query.values()))}
    return macro, per_query, excluded
