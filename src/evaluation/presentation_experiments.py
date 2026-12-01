"""Experiments for the presentation branch. Tuning uses the DEV split only.

Run the steps in order (each writes JSON to outputs/presentation/):

    python -m src.evaluation.presentation_experiments equivalence   # inverted BM25 == rank_bm25
    python -m src.evaluation.presentation_experiments ablation      # preprocessing, TF-IDF and BM25, dev
    python -m src.evaluation.presentation_experiments bm25-grid     # k1 x b, dev
    python -m src.evaluation.presentation_experiments fusion        # RRF k, alpha, candidate depth, dev
    # freeze the chosen values in config.py, then:
    python -m src.evaluation.run_baselines --split test --output-dir outputs/presentation
    python -m src.evaluation.presentation_experiments latency       # warmup + repeated timing, test queries
    python -m src.evaluation.presentation_experiments analysis      # CIs, Holm, error analysis, demo queries

Nothing here reads test relevance judgments except ``analysis``, which only describes the frozen
final run, and ``equivalence``, which compares scores (no judgments involved).
"""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import json
import logging
from pathlib import Path
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from config import DEFAULTS, DATA_DIR, OUTPUT_DIR, PreprocessingConfig
from src.base_models.bm25 import BM25Retriever, InvertedBM25
from src.base_models.hybrid import fuse
from src.base_models.utils import document_text, top_k
from src.data_loader import load_fiqa
from src.preprocessing import TextPreprocessor
from .baselines import build_retriever, environment
from .metrics import evaluate_rankings

log = logging.getLogger(__name__)
RESULTS = OUTPUT_DIR / "presentation"
TARGET = "nDCG@10"
CUTOFFS = (1, 3, 5, 10, 20, 100)
REPORTED = ("nDCG@10", "MAP@10", "MRR@10", "Precision@10", "Recall@10", "Recall@100")

PREPROCESSING = {
    "default": PreprocessingConfig(),
    "stopwords": PreprocessingConfig(remove_stopwords=True),
    "stemming": PreprocessingConfig(stemming=True),
    "lemmatization": PreprocessingConfig(lemmatization=True),
    "stopwords+stemming": PreprocessingConfig(remove_stopwords=True, stemming=True),
    "stopwords+lemmatization": PreprocessingConfig(remove_stopwords=True, lemmatization=True),
}
# Decided before running: preprocessing changes the vocabulary, so it must earn its place.
MIN_PREPROCESSING_GAIN = 0.005
K1_GRID = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
B_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
RRF_KS = (1, 5, 10, 20, 30, 40, 60, 80, 100, 150, 200)
ALPHAS = tuple(round(i * 0.05, 2) for i in range(21))
DEPTHS = (20, 50, 100, 200)
ORIGINAL = {"preprocessing": "default", "bm25_k1": 1.5, "bm25_b": 0.75, "rrf_k": 5, "hybrid_alpha": 0.3,
            "fusion_candidate_k": 100}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(name, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Saved", path)
    return path


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def dev_data(data_dir=DATA_DIR):
    corpus, queries, qrels = load_fiqa("dev", data_dir, download=False)
    return corpus, queries, qrels


def pick(metrics):
    return {key: metrics[key] for key in REPORTED if key in metrics}


def lexical_runs(doc_ids, scorer, queries, depth=100):
    runs, latencies = {}, []
    for qid, query in queries.items():
        start = time.perf_counter()
        values = scorer(query)
        runs[qid] = [] if values is None else top_k(doc_ids, values, depth)
        latencies.append((time.perf_counter() - start) * 1000)
    return runs, float(np.mean(latencies))


# --------------------------------------------------------------------------------------------- steps
def equivalence(args):
    """Score-level comparison of the inverted engine against rank_bm25 on every dev and test query."""
    corpus, dev_q, _ = load_fiqa("dev", args.data_dir, download=False)
    _, test_q, _ = load_fiqa("test", args.data_dir, download=False)
    queries = {**{f"dev:{k}": v for k, v in dev_q.items()}, **{f"test:{k}": v for k, v in test_q.items()}}
    if args.limit:
        queries = dict(list(queries.items())[:args.limit])
    out = {"created_at_utc": now(), "queries": len(queries), "k1": DEFAULTS.bm25_k1, "b": DEFAULTS.bm25_b,
           "epsilon": DEFAULTS.bm25_epsilon, "preprocessing": asdict(DEFAULTS.preprocessing), "engines": {}}
    retrievers = {}
    for engine in ("inverted", "rank_bm25"):
        gc.collect()
        start = time.perf_counter()
        retrievers[engine] = BM25Retriever(corpus, k1=DEFAULTS.bm25_k1, b=DEFAULTS.bm25_b,
                                           epsilon=DEFAULTS.bm25_epsilon, preprocessing=DEFAULTS.preprocessing,
                                           engine=engine)
        out["engines"][engine] = {"build_seconds": time.perf_counter() - start}
    out["engines"]["inverted"]["index_megabytes"] = retrievers["inverted"].index.nbytes() / 2**20
    exact = ranking_equal = 0
    max_diff, timings = 0.0, {"inverted": [], "rank_bm25": []}
    for query in queries.values():
        scores = {}
        for engine, retriever in retrievers.items():
            start = time.perf_counter()
            scores[engine] = retriever.scores(query)
            timings[engine].append((time.perf_counter() - start) * 1000)
        a, b = scores["inverted"], scores["rank_bm25"]
        if a is None or b is None:
            exact += a is None and b is None
            ranking_equal += a is None and b is None
            continue
        exact += bool(np.array_equal(a, b))
        max_diff = max(max_diff, float(np.abs(a - b).max()))
        ids = retrievers["inverted"].doc_ids
        ranking_equal += top_k(ids, a, 100) == top_k(ids, b, 100)
    for engine, values in timings.items():
        out["engines"][engine].update(mean_score_ms=float(np.mean(values)), median_score_ms=float(np.median(values)))
    out.update(bitwise_identical_score_vectors=exact, identical_top100_rankings=ranking_equal,
               max_absolute_score_difference=max_diff,
               note="Full score vectors over all 57,638 passages compared with numpy.array_equal.")
    save("bm25_equivalence.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "engines"}, indent=2), json.dumps(out["engines"], indent=2))


def evaluate_lexical(corpus, queries, qrels, config, k1, b):
    preprocessor = TextPreprocessor(config)
    doc_ids = sorted(corpus)
    start = time.perf_counter()
    tokens = [preprocessor(document_text(corpus[d])) for d in doc_ids]
    tokenize_seconds = time.perf_counter() - start
    vocabulary = {t for doc in tokens for t in doc}
    row = {"vocabulary_size": len(vocabulary), "mean_document_tokens": float(np.mean([len(t) for t in tokens])),
           "tokenize_seconds": tokenize_seconds,
           "mean_query_tokens": float(np.mean([len(preprocessor(q)) for q in queries.values()]))}
    # TF-IDF exactly as TfidfRetriever builds it, from the same tokens.
    start = time.perf_counter()
    vectorizer = TfidfVectorizer(analyzer=lambda doc: doc, norm="l2", dtype=np.float32)
    matrix = vectorizer.fit_transform(tokens)
    tfidf_build = time.perf_counter() - start

    def tfidf_scores(query):
        vector = vectorizer.transform([preprocessor(query)])
        return None if vector.nnz == 0 else (matrix @ vector.T).toarray().ravel()

    runs, latency = lexical_runs(doc_ids, tfidf_scores, queries)
    metrics, _, _ = evaluate_rankings(qrels, runs, CUTOFFS)
    row["tfidf"] = {**pick(metrics), "build_seconds": tfidf_build, "mean_query_ms": latency,
                    "index_megabytes": (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 2**20}
    del matrix, vectorizer
    start = time.perf_counter()
    index = InvertedBM25(tokens, k1, b, DEFAULTS.bm25_epsilon)
    bm25_build = time.perf_counter() - start

    def bm25_scores(query):
        terms = preprocessor(query)
        return index.get_scores(terms) if any(t in index.vocabulary for t in terms) else None

    runs, latency = lexical_runs(doc_ids, bm25_scores, queries)
    metrics, _, _ = evaluate_rankings(qrels, runs, CUTOFFS)
    row["bm25"] = {**pick(metrics), "build_seconds": bm25_build, "mean_query_ms": latency,
                   "index_megabytes": index.nbytes() / 2**20}
    return row, tokens, preprocessor


def ablation(args):
    corpus, queries, qrels = dev_data(args.data_dir)
    rows = {}
    for name, config in PREPROCESSING.items():
        log.info("Preprocessing ablation: %s", name)
        rows[name], _, _ = evaluate_lexical(corpus, queries, qrels, config, args.k1, args.b)
        rows[name]["config"] = asdict(config)
        print(f"{name:26} vocab={rows[name]['vocabulary_size']:6}  TF-IDF {TARGET}={rows[name]['tfidf'][TARGET]:.4f}"
              f"  BM25 {TARGET}={rows[name]['bm25'][TARGET]:.4f}")
        gc.collect()
    default = rows["default"]["bm25"][TARGET]
    best = max(rows, key=lambda n: rows[n]["bm25"][TARGET])
    chosen = best if rows[best]["bm25"][TARGET] - default >= MIN_PREPROCESSING_GAIN else "default"
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    finance = sorted(w for w in ENGLISH_STOP_WORDS if w in {
        "not", "no", "nor", "never", "none", "nothing", "without", "cannot", "interest", "bill", "amount",
        "up", "down", "more", "less", "over", "under", "back", "top", "own", "first", "last"})
    sample = TextPreprocessor(PREPROCESSING["stopwords+stemming"])
    save(args.output or f"preprocessing_ablation_dev_k1_{args.k1}_b_{args.b}.json", {
        "created_at_utc": now(), "split": "dev", "evaluated_queries": len(queries), "bm25_k1": args.k1,
        "bm25_b": args.b, "selection_metric": f"BM25 dev {TARGET}",
        "selection_rule": f"keep the default unless another configuration improves BM25 dev {TARGET} by at least "
                          f"{MIN_PREPROCESSING_GAIN} (decided before running)",
        "configurations": rows, "best_by_bm25": best, "chosen": chosen,
        "stopword_list": "scikit-learn ENGLISH_STOP_WORDS (318 words)",
        "removed_finance_and_negation_words": finance,
        "examples": {w: sample(w) for w in ("investing", "investment", "investor", "taxes", "taxed", "mortgages",
                                            "401k", "s&p", "ira", "doesn't")},
    })


def bm25_grid(args):
    corpus, queries, qrels = dev_data(args.data_dir)
    config = PREPROCESSING[args.preprocessing]
    preprocessor = TextPreprocessor(config)
    doc_ids = sorted(corpus)
    tokens = [preprocessor(document_text(corpus[d])) for d in doc_ids]
    query_tokens = {q: preprocessor(t) for q, t in queries.items()}
    index = InvertedBM25(tokens, ORIGINAL["bm25_k1"], ORIGINAL["bm25_b"], DEFAULTS.bm25_epsilon)
    grid = []
    for k1 in K1_GRID:
        for b in B_GRID:
            index.set_parameters(k1, b)
            runs = {}
            for qid, terms in query_tokens.items():
                runs[qid] = top_k(doc_ids, index.get_scores(terms), 100) if any(
                    t in index.vocabulary for t in terms) else []
            metrics, _, _ = evaluate_rankings(qrels, runs, CUTOFFS)
            grid.append({"k1": k1, "b": b, "metrics": pick(metrics)})
            print(f"k1={k1:.2f} b={b:.2f}  {TARGET}={metrics[TARGET]:.4f}  MAP@10={metrics['MAP@10']:.4f}  "
                  f"R@100={metrics['Recall@100']:.4f}")
    best = max(grid, key=lambda r: (r["metrics"][TARGET], -abs(r["k1"] - 1.5) - abs(r["b"] - 0.75)))
    original = next(r for r in grid if r["k1"] == ORIGINAL["bm25_k1"] and r["b"] == ORIGINAL["bm25_b"])
    save("bm25_grid_dev.json", {
        "created_at_utc": now(), "split": "dev", "evaluated_queries": len(queries), "preprocessing": args.preprocessing,
        "epsilon": DEFAULTS.bm25_epsilon, "selection_metric": f"dev {TARGET}",
        "tie_break": "closest to the original k1 = 1.5, b = 0.75", "k1_values": list(K1_GRID),
        "b_values": list(B_GRID), "grid": grid, "original": original, "best": best,
        "improvement": best["metrics"][TARGET] - original["metrics"][TARGET],
        "note": "b = 1.0 is evaluated with the inverted engine; rank_bm25 produces NaN for the 38 empty passages there."})


def dense_and_bm25_runs(corpus, queries, settings, depth):
    bm25 = build_retriever("bm25", corpus, settings)
    lexical = {q: bm25.retrieve(t, depth) for q, t in queries.items()}
    del bm25
    gc.collect()
    dense = build_retriever("dense", corpus, settings)
    semantic = {q: dense.retrieve(t, depth) for q, t in queries.items()}
    return lexical, semantic, dense


def fusion(args):
    corpus, queries, qrels = dev_data(args.data_dir)
    settings = replace(DEFAULTS, preprocessing=PREPROCESSING[args.preprocessing], bm25_k1=args.k1, bm25_b=args.b)
    lexical, semantic, _ = dense_and_bm25_runs(corpus, queries, settings, max(DEPTHS))
    single = {}
    for name, runs in (("bm25", lexical), ("dense", semantic)):
        metrics, _, _ = evaluate_rankings(qrels, {q: r[:100] for q, r in runs.items()}, CUTOFFS)
        single[name] = pick(metrics)
    depths = {}
    for depth in DEPTHS:
        cut = tuple(k for k in CUTOFFS if k <= 20) + ((100,) if depth >= 100 else ())

        def score(method, **params):
            runs = {q: fuse(method, lexical[q][:depth], semantic[q][:depth], **params)[:100] for q in qrels}
            metrics, _, _ = evaluate_rankings(qrels, runs, cut)
            return pick(metrics)

        rrf = [{"rrf_k": k, "metrics": score("rrf", rrf_k=k)} for k in RRF_KS]
        weighted = [{"alpha": a, "metrics": score("weighted", alpha=a)} for a in ALPHAS]
        best_rrf = max(rrf, key=lambda r: (r["metrics"][TARGET], -r["rrf_k"]))
        best_w = max(weighted, key=lambda r: (r["metrics"][TARGET], -r["alpha"]))
        depths[depth] = {"rrf_grid": rrf, "weighted_grid": weighted, "best_rrf": best_rrf, "best_weighted": best_w,
                         "cutoffs": list(cut)}
        print(f"depth {depth:3}: RRF k={best_rrf['rrf_k']} {TARGET}={best_rrf['metrics'][TARGET]:.4f} | "
              f"weighted alpha={best_w['alpha']} {TARGET}={best_w['metrics'][TARGET]:.4f}")
    # Shared candidate depth for both hybrids: best weighted-fusion dev nDCG@10, ties to the smaller depth.
    # Depths below 100 cannot supply a 100-deep evaluated ranking, so only 100 and 200 are eligible.
    eligible = [d for d in DEPTHS if d >= 100]
    depth = max(eligible, key=lambda d: (round(depths[d]["best_weighted"]["metrics"][TARGET], 4), -d))
    chosen = {"fusion_candidate_k": depth, "rrf_k": depths[depth]["best_rrf"]["rrf_k"],
              "hybrid_alpha": depths[depth]["best_weighted"]["alpha"]}
    latency = fusion_latency(corpus, queries, settings, chosen)
    save("fusion_tuning_dev.json", {
        "created_at_utc": now(), "split": "dev", "evaluated_queries": len(queries), "selection_metric": TARGET,
        "preprocessing": args.preprocessing, "bm25_k1": args.k1, "bm25_b": args.b, "dev_single_models": single,
        "depths": {str(d): v for d, v in depths.items()}, "chosen": chosen, "depth_latency": latency,
        "depth_rule": "best weighted-fusion dev nDCG@10 (rounded to 4 decimals) among depths >= 100, ties to the "
                      "smaller depth. Depths 20 and 50 are reported but cannot fill a 100-deep evaluated ranking.",
        "tie_break": "smaller parameter value", "original": {k: ORIGINAL[k] for k in ("rrf_k", "hybrid_alpha",
                                                                                     "fusion_candidate_k")},
        "note": "Test-split judgments are never read by this step."})


def fusion_latency(corpus, queries, settings, chosen, sample=100):
    """End-to-end hybrid latency per candidate depth on the first dev queries (warmup excluded)."""
    from src.base_models import HybridRetriever
    bm25, dense = build_retriever("bm25", corpus, settings), build_retriever("dense", corpus, settings)
    texts = list(queries.values())[:sample]
    out = {}
    for depth in DEPTHS:
        hybrid = HybridRetriever(bm25, dense, "weighted", alpha=chosen["hybrid_alpha"], candidate_k=depth)
        for text in texts[:10]:
            hybrid.retrieve(text, 10)
        values = []
        for text in texts:
            start = time.perf_counter()
            hybrid.retrieve(text, 10)
            values.append((time.perf_counter() - start) * 1000)
        out[str(depth)] = {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values)),
                           "p95_ms": float(np.percentile(values, 95)), "queries": len(values)}
    return out


def latency(args):
    """Warmup, then repeated timed passes over the same test queries for every model, one process."""
    from src.base_models import HybridRetriever
    corpus, queries, _ = load_fiqa("test", args.data_dir, download=False)
    texts = list(queries.values())
    out = {"created_at_utc": now(), "queries": len(texts), "repeats": args.repeats, "warmup_queries": args.warmup,
           "k": 100, "environment": environment(), "settings": asdict(DEFAULTS), "models": {}, "one_time": {},
           "load_average_before": list(__import__("os").getloadavg()) if hasattr(__import__("os"), "getloadavg") else None}
    import torch
    out["torch_threads"] = torch.get_num_threads()
    out["thread_limits"] = args.threads
    start = time.perf_counter()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(DEFAULTS.dense_model, revision=DEFAULTS.dense_revision, device=DEFAULTS.device)
    out["one_time"]["dense_model_load_seconds"] = time.perf_counter() - start
    del model
    built = {}
    for name in ("tfidf", "bm25", "dense"):
        start = time.perf_counter()
        built[name] = build_retriever(name, corpus, DEFAULTS)
        out["one_time"][f"{name}_initialization_seconds"] = time.perf_counter() - start
    out["one_time"]["dense_embedding_cache_hit"] = built["dense"].cache_hit
    out["one_time"]["dense_corpus_encoding_minutes_original_run"] = 41
    built["hybrid_rrf"] = HybridRetriever(built["bm25"], built["dense"], "rrf", rrf_k=DEFAULTS.rrf_k,
                                          candidate_k=DEFAULTS.fusion_candidate_k)
    built["hybrid_weighted"] = HybridRetriever(built["bm25"], built["dense"], "weighted", alpha=DEFAULTS.hybrid_alpha,
                                               candidate_k=DEFAULTS.fusion_candidate_k)
    start = time.perf_counter()
    built["bm25_rank_bm25"] = BM25Retriever(corpus, k1=DEFAULTS.bm25_k1, b=DEFAULTS.bm25_b, epsilon=DEFAULTS.bm25_epsilon,
                                            preprocessing=DEFAULTS.preprocessing, engine="rank_bm25")
    out["one_time"]["bm25_rank_bm25_initialization_seconds"] = time.perf_counter() - start
    for name, retriever in built.items():
        subset = texts[:args.reference_queries] if name == "bm25_rank_bm25" else texts
        repeats = 1 if name == "bm25_rank_bm25" else args.repeats
        for text in texts[:args.warmup]:
            retriever.retrieve(text, 100)
        values = []
        for _ in range(repeats):
            for text in subset:
                started = time.perf_counter()
                retriever.retrieve(text, 100)
                values.append((time.perf_counter() - started) * 1000)
        out["models"][name] = {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values)),
                               "p95_ms": float(np.percentile(values, 95)), "measurements": len(values),
                               "queries": len(subset), "repeats": repeats}
        print(f"{name:18} mean {np.mean(values):7.2f} ms  median {np.median(values):7.2f}  p95 "
              f"{np.percentile(values, 95):7.2f}  (n={len(values)})")
    out["definition"] = ("perf_counter wall time of retriever.retrieve(query, 100) in one process after warmup, with "
                         "BLAS limited to 1 thread and PyTorch to at most 4 (src/runtime.py); "
                         "includes preprocessing, dense query encoding, exact scoring, sorting and, for hybrids, "
                         "both component searches and fusion. Index building and model loading are reported "
                         "separately under one_time. bm25_rank_bm25 is the original library path, timed once on a "
                         "subset because it is slow.")
    import os
    out["load_average_after"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    save("latency_test.json", out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("equivalence", "ablation", "bm25-grid", "fusion", "latency", "analysis"))
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--preprocessing", choices=list(PREPROCESSING), default="default")
    parser.add_argument("--k1", type=float, default=ORIGINAL["bm25_k1"])
    parser.add_argument("--b", type=float, default=ORIGINAL["bm25_b"])
    parser.add_argument("--output", help="Override the output filename (ablation)")
    parser.add_argument("--limit", type=int, help="Equivalence: only the first N queries")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--reference-queries", type=int, default=100)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.runtime import configure_threads
    args.threads = configure_threads()
    if args.step == "analysis":
        from .presentation_analysis import main as analysis_main
        return analysis_main()
    {"equivalence": equivalence, "ablation": ablation, "bm25-grid": bm25_grid, "fusion": fusion,
     "latency": latency}[args.step](args)


if __name__ == "__main__":
    main()
