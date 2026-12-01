"""Reproducible, failure-aware benchmarking of baselines and hybrids. Qrels never enter model factories."""
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
from pathlib import Path
import time
import numpy as np
from config import DEFAULTS
from src.base_models import TfidfRetriever, BM25Retriever, DenseRetriever, HybridRetriever
from src.base_models.utils import corpus_fingerprint
from .metrics import eligible_qrels, evaluate_rankings, validate_cutoffs

log = logging.getLogger(__name__)
BASELINE_NAMES = ("tfidf", "bm25", "dense")
HYBRID_NAMES = ("hybrid_rrf", "hybrid_weighted")
MODEL_NAMES = BASELINE_NAMES + HYBRID_NAMES
HYBRID_COMPONENTS = ("bm25", "dense")
TIMING = ("perf_counter wall time. Initialization includes model loading, index preparation or cache loading; "
          "dataset loading excluded. Query latency includes preprocessing, dense query encoding, exact scoring, "
          "sorting and result conversion; hybrid latency includes both component retrievals and fusion; metric computation excluded. No warmup queries "
          "(see outputs/presentation/latency_test.json for the warmed-up, repeated benchmark). Retrieval seconds is "
          "the sum of query latencies. Models run sequentially. Cached initialization is explicitly identified.")


def build_hybrid(name, lexical, semantic, settings=DEFAULTS):
    """Fuse two already-built component retrievers; settings come from the dev-split tuning."""
    method = {"hybrid_rrf": "rrf", "hybrid_weighted": "weighted"}.get(name)
    if method is None:
        raise ValueError(f"Unknown hybrid model {name!r}")
    return HybridRetriever(lexical, semantic, method, alpha=settings.hybrid_alpha, rrf_k=settings.rrf_k,
                           candidate_k=settings.fusion_candidate_k)


def build_retriever(name, corpus, settings=DEFAULTS):
    if name in HYBRID_NAMES:
        return build_hybrid(name, *(build_retriever(c, corpus, settings) for c in HYBRID_COMPONENTS), settings)
    if name == "tfidf":
        return TfidfRetriever(corpus, preprocessing=settings.preprocessing)
    if name == "bm25":
        return BM25Retriever(corpus, k1=settings.bm25_k1, b=settings.bm25_b,
                             epsilon=settings.bm25_epsilon, preprocessing=settings.preprocessing)
    if name == "dense":
        return DenseRetriever(corpus, model_name=settings.dense_model, revision=settings.dense_revision,
                              batch_size=settings.batch_size, device=settings.device, cache_dir=settings.cache_dir)
    raise ValueError(f"Unknown model {name!r}")


def model_metadata(name, settings):
    if name in HYBRID_NAMES:
        method = "rrf" if name == "hybrid_rrf" else "weighted"
        params = {"method": method, "components": list(HYBRID_COMPONENTS),
                  "candidate_k_per_component": settings.fusion_candidate_k,
                  "lexical_candidates": "BM25 hits with score > 0",
                  "bm25": {"k1": settings.bm25_k1, "b": settings.bm25_b, "epsilon": settings.bm25_epsilon},
                  "tuned_on": "dev split (outputs/presentation/fusion_tuning_dev.json), frozen before test"}
        params.update({"rrf_k": settings.rrf_k} if method == "rrf" else
                      {"bm25_weight_alpha": settings.hybrid_alpha, "dense_weight": round(1 - settings.hybrid_alpha, 6),
                       "normalization": "per-query min-max over each candidate list; missing = 0"})
        return {"family": "hybrid",
                "checkpoint": f"rank_bm25.BM25Okapi + {settings.dense_model}",
                "revision": settings.dense_revision,
                "preprocessing": {"bm25": asdict(settings.preprocessing), "dense": "title + text, natural language"},
                "hyperparameters": params}
    if name == "dense":
        return {"family": "baseline", "checkpoint": settings.dense_model, "revision": settings.dense_revision,
                "preprocessing": {"text": "title + text, natural language", "normalization": "l2 embeddings"},
                "hyperparameters": {"batch_size": settings.batch_size, "device": settings.device or "auto",
                                    "similarity": "exact cosine", "dtype": "float32"}}
    return {"family": "baseline",
            "checkpoint": "sklearn.feature_extraction.text.TfidfVectorizer" if name == "tfidf" else "rank_bm25.BM25Okapi",
            "preprocessing": asdict(settings.preprocessing),
            "hyperparameters": {"norm": "l2", "smooth_idf": True, "sublinear_tf": False, "dtype": "float32"}
            if name == "tfidf" else {"k1": settings.bm25_k1, "b": settings.bm25_b, "epsilon": settings.bm25_epsilon,
                                     "engine": "inverted index; scores identical to rank_bm25.BM25Okapi"}}


def environment():
    packages = {}
    for package in ("beir", "numpy", "scipy", "scikit-learn", "rank-bm25", "torch", "sentence-transformers",
                    "transformers", "pytrec-eval-terrier", "streamlit"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "unavailable"
    hardware = {}
    for source, field, key in (("/proc/cpuinfo", "model name", "cpu_model"),
                               ("/proc/meminfo", "MemTotal", "system_memory")):
        try:
            for line in Path(source).read_text().splitlines():
                if line.split(":", 1)[0].strip() == field:
                    hardware[key] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass  # /proc is Linux-specific; platform and package data remain available.
    from src.runtime import _configured
    return {"python": platform.python_version(), "thread_limits": _configured, "platform": platform.platform(),
            "processor": platform.processor(), "logical_cpus": os.cpu_count(), "packages": packages,
            "hardware": hardware,
            "thread_environment": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def run_baselines(corpus, queries, qrels, *, split="test", dataset="fiqa", models=MODEL_NAMES,
                  k_values=DEFAULTS.k_values, settings=DEFAULTS, skip_dense=False,
                  max_queries=None, factory=None):
    ks = validate_cutoffs(k_values)
    if not models or len(set(models)) != len(models) or any(m not in MODEL_NAMES for m in models):
        raise ValueError(f"Choose unique model names from {', '.join(MODEL_NAMES)}")
    if not corpus:
        raise ValueError("Corpus must not be empty")
    judged, excluded = eligible_qrels(qrels)
    if set(judged) - set(queries):
        raise ValueError("Judged query IDs are missing from queries")
    if any(d not in corpus for rels in qrels.values() for d in rels):
        raise ValueError("Qrels reference documents outside the corpus")
    ids = sorted(judged)
    if max_queries is not None:
        from src.base_models.utils import validate_k
        validate_k(max_queries)
        ids = ids[:max_queries]
    selected = {q: queries[q] for q in ids}
    labels = {q: judged[q] for q in ids}
    query_hash = hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": dataset, "split": split, "documents": len(corpus),
              "corpus_sha256": corpus_fingerprint(corpus), "queries_sha256": query_hash,
              "qrels_sha256": hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest(),
              "evaluated_queries": len(ids), "available_evaluable_queries": len(judged),
              "query_ids": ids, "excluded_no_positive_qrels": excluded,
              "unjudged_query_count": len(set(queries) - set(qrels)),
              "mode": "smoke-query-subset-full-corpus" if max_queries is not None else "full-split-full-corpus",
              "k_values": ks, "settings": asdict(settings), "timing_definition": TIMING,
              "metric_policy": "Binary, macro per query; P divides by k; AP divides by all relevant documents; "
                               "no-positive qrels excluded; missing rankings zero; matching query/document IDs retained.",
              "environment": environment(), "models": []}
    factory = factory or build_retriever
    for name in MODEL_NAMES:
        row = {"model": name, **model_metadata(name, settings), "status": "skipped", "error": None,
               "metrics": None, "initialization_seconds": None, "retrieval_seconds": None,
               "query_latency_mean_ms": None, "query_latency_median_ms": None, "query_latency_p95_ms": None}
        report["models"].append(row)
        needs_dense = name == "dense" or name in HYBRID_NAMES
        if name not in models or (needs_dense and skip_dense):
            row["error"] = ("Not requested" if name not in models else
                            "Disabled with --skip-dense" if name == "dense" else
                            "Requires the dense component, disabled with --skip-dense")
            continue
        retriever = None
        started = time.perf_counter()
        try:
            log.info("Initializing %s", name)
            if name in HYBRID_NAMES:
                # Components are built afresh through the same factory, so initialization time
                # is the honest from-scratch cost and tests can inject a mocked encoder.
                retriever = build_hybrid(name, *(factory(c, corpus, settings) for c in HYBRID_COMPONENTS),
                                         settings)
                row["embedding_cache_hit"] = getattr(retriever.semantic, "cache_hit", False)
            else:
                retriever = factory(name, corpus, settings)
                row["embedding_cache_hit"] = getattr(retriever, "cache_hit", False)
            row["initialization_seconds"] = time.perf_counter() - started
            if name == "dense":
                row["resolved_revision"] = getattr(retriever, "resolved_revision", None)
                row["actual_device"] = getattr(retriever, "device", "unknown")
                row["max_sequence_length"] = getattr(retriever.encoder, "max_seq_length", None)
                row["embedding_dimensions"] = retriever.embeddings.shape[1]
            rankings, latencies = {}, {}
            for i, (qid, query) in enumerate(selected.items(), 1):
                started_query = time.perf_counter()
                rankings[qid] = retriever.retrieve(query, max(ks))
                latencies[qid] = (time.perf_counter() - started_query) * 1000
                if i % 100 == 0:
                    log.info("%s: %s/%s queries", name, i, len(selected))
            metrics, per_query, _ = evaluate_rankings(labels, rankings, ks)
            values = list(latencies.values())
            row.update(status="success", metrics=metrics, per_query=per_query, rankings=rankings,
                       query_latencies_ms=latencies, retrieval_seconds=sum(values) / 1000,
                       query_latency_mean_ms=float(np.mean(values)), query_latency_median_ms=float(np.median(values)),
                       query_latency_p95_ms=float(np.percentile(values, 95)))
        except Exception as exc:
            if row["initialization_seconds"] is None:
                row["initialization_seconds"] = time.perf_counter() - started
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            log.exception("%s failed", name)
        finally:
            del retriever
            gc.collect()
    return report


def save_report(report, output_dir):
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = target / "baseline_eval.json", target / "baseline_eval.csv"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    common = {key: value for key, value in report.items() if key not in ("models", "query_ids")}
    for model in report["models"]:
        row = {**common, **{k: v for k, v in model.items() if k not in ("metrics", "rankings", "per_query", "query_latencies_ms")},
               **(model["metrics"] or {})}
        rows.append({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path
