"""Original fusion tuner (first project run): choose RRF k and alpha on the DEV split, never on test.

Kept to reproduce outputs/fusion_tuning_dev.json with the original settings (default preprocessing,
k1 = 1.5, b = 0.75, 100 candidates). The presentation branch retunes fusion together with the
candidate depth in ``python -m src.evaluation.presentation_experiments fusion``.

Reads the BM25 and dense top-100 rankings already saved by

    python -m src.evaluation.run_baselines --split dev --models tfidf bm25 dense --output-dir outputs/dev

re-fuses them offline with exactly the functions the live HybridRetriever uses, sweeps
the RRF constant and the weighted-fusion BM25 weight, and writes the full grid to
outputs/fusion_tuning_dev.json. The selected values are then frozen in config.py before
the test evaluation is run. Selection criterion: dev nDCG@10 (ties -> smaller value).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from config import ORIGINAL_SETTINGS as DEFAULTS, DATA_DIR, OUTPUT_DIR
from src.base_models.hybrid import fuse
from src.data_loader import load_fiqa
from .metrics import evaluate_rankings

ALPHAS = tuple(round(i * 0.05, 2) for i in range(21))
RRF_KS = (1, 5, 10, 20, 30, 40, 60, 80, 100, 150, 200)
CUTOFFS = (1, 3, 5, 10, 20, 100)
TARGET = "nDCG@10"


def saved_rankings(report, name):
    row = next((m for m in report["models"] if m["model"] == name and m["status"] == "success"), None)
    if row is None:
        raise ValueError(f"The dev report has no successful {name} run")
    return {qid: [(doc, float(score)) for doc, score in hits] for qid, hits in row["rankings"].items()}


def sweep(qrels, lexical, semantic, depth):
    def score(method, **params):
        runs = {qid: fuse(method, lexical.get(qid, []), semantic.get(qid, []), **params)[:depth]
                for qid in qrels}
        macro, _, _ = evaluate_rankings(qrels, runs, CUTOFFS)
        return macro

    rrf = [{"rrf_k": k, "metrics": score("rrf", rrf_k=k)} for k in RRF_KS]
    weighted = [{"alpha": a, "metrics": score("weighted", alpha=a)} for a in ALPHAS]
    return rrf, weighted


def best(rows, key):
    return max(rows, key=lambda row: (row["metrics"][TARGET], -row[key]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-report", default=str(OUTPUT_DIR / "dev" / "baseline_eval.json"))
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output", default=str(OUTPUT_DIR / "fusion_tuning_dev.json"))
    args = parser.parse_args(argv)
    report = json.loads(Path(args.dev_report).read_text(encoding="utf-8"))
    if report["split"] != "dev":
        raise SystemExit(f"Refusing to tune on split {report['split']!r}: tuning must use dev")
    depth = max(report["k_values"])
    if depth < DEFAULTS.fusion_candidate_k:
        raise SystemExit(f"Saved rankings are only {depth} deep; need {DEFAULTS.fusion_candidate_k}")
    _, _, qrels = load_fiqa("dev", args.data_dir, download=False)
    ids = report["query_ids"]
    qrels = {qid: qrels[qid] for qid in ids}
    lexical, semantic = saved_rankings(report, "bm25"), saved_rankings(report, "dense")
    rrf, weighted = sweep(qrels, lexical, semantic, depth)
    baselines = {m["model"]: m["metrics"] for m in report["models"] if m["status"] == "success"}
    chosen = {"rrf_k": best(rrf, "rrf_k")["rrf_k"], "hybrid_alpha": best(weighted, "alpha")["alpha"]}
    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "split": "dev",
              "evaluated_queries": len(ids), "candidate_k_per_component": DEFAULTS.fusion_candidate_k,
              "selection_metric": TARGET, "tie_break": "smaller parameter value",
              "source_report": str(args.dev_report), "dev_baselines": baselines,
              "rrf_grid": rrf, "weighted_grid": weighted, "chosen": chosen,
              "note": "Test-split qrels are never read by this script."}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"dev queries: {len(ids)}  |  BM25 {TARGET}={baselines['bm25'][TARGET]:.4f}  "
          f"Dense {TARGET}={baselines['dense'][TARGET]:.4f}")
    for row in rrf:
        print(f"  RRF k={row['rrf_k']:>3}  {TARGET}={row['metrics'][TARGET]:.4f}")
    for row in weighted:
        print(f"  weighted alpha={row['alpha']:.2f}  {TARGET}={row['metrics'][TARGET]:.4f}")
    print("Chosen on dev:", chosen, "->", args.output)


if __name__ == "__main__":
    main()
