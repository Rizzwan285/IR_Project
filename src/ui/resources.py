"""Cached, Streamlit-aware access to the corpus, retrievers and saved reports.

Model factories are looked up on the ``baselines`` module at call time (not imported by
name) so tests can inject an offline encoder. Hybrids reuse the cached BM25 and Dense
retrievers instead of building second copies of either index.

Lexical indexes live only in memory and are built from config.DEFAULTS, so a changed
preprocessing or k1/b setting can never reuse an old index: restarting the app rebuilds it.
The dense embedding cache on disk is keyed by corpus, checkpoint and device (see dense.py).
"""
from pathlib import Path
import streamlit as st
import src.evaluation.baselines as baselines
from config import DEFAULTS, OUTPUT_DIR, PRESENTATION_DIR
from src.data_loader import load_corpus, load_judgments
from src.inspect_dataset import summarize_dataset
from src.ui import report_service as reports
from src.ui.search_service import SearchService


def default_output_dir():
    """The final presentation run if it exists, else the original project run."""
    return PRESENTATION_DIR if (PRESENTATION_DIR / "baseline_eval.json").exists() else OUTPUT_DIR


@st.cache_resource(show_spinner="Loading the 57,638 FiQA passages...")
def corpus(data_dir):
    return load_corpus(data_dir)


@st.cache_resource(show_spinner="Building the index for this model (once per session)...")
def retriever(name, data_dir):
    if name in baselines.HYBRID_NAMES:
        return baselines.build_hybrid(name, retriever("bm25", data_dir), retriever("dense", data_dir), DEFAULTS)
    return baselines.build_retriever(name, corpus(data_dir), DEFAULTS)


def service(name, data_dir):
    return SearchService(corpus(data_dir), retriever(name, data_dir), name)


@st.cache_resource(show_spinner=False)
def lexical_preprocessor():
    from src.preprocessing import TextPreprocessor
    return TextPreprocessor(DEFAULTS.preprocessing)


@st.cache_resource(show_spinner="Loading judged questions...")
def judgments(split, data_dir):
    return load_judgments(split, corpus(data_dir), data_dir)


@st.cache_resource(show_spinner=False)
def benchmark_lookup(data_dir):
    """Exact benchmark question text -> (split, query id, relevant passage ids), for dev and test."""
    lookup = {}
    for split in ("dev", "test"):
        try:
            queries, qrels = judgments(split, data_dir)
        except Exception:
            continue
        for qid, text in queries.items():
            lookup[" ".join(text.lower().split())] = (split, qid, {d for d, r in qrels[qid].items() if r > 0})
    return lookup


def benchmark_match(query, data_dir):
    try:
        return benchmark_lookup(data_dir).get(" ".join(query.lower().split()))
    except Exception:
        return None


@st.cache_data(show_spinner="Inspecting the dataset...")
def summary(data_dir):
    return summarize_dataset(data_dir)


def stamp(output_dir, filename="baseline_eval.json"):
    path = Path(output_dir) / filename
    return path.stat().st_mtime_ns if path.exists() else None


@st.cache_resource(show_spinner="Reading the benchmark report...")
def _report(output_dir, version):
    return reports.load_report(output_dir)


def report(output_dir):
    """Read-only shared report (cache_resource: a 30 MB report is not copied per rerun)."""
    return _report(output_dir, stamp(output_dir))


def original_report():
    """The first project run, kept unchanged for the original versus final comparison."""
    return _report(str(OUTPUT_DIR), stamp(OUTPUT_DIR))


@st.cache_data(show_spinner="Running paired randomization tests (10,000 permutations per pair)...")
def significance(output_dir, metric, version):
    return reports.significance_table(report(output_dir), metric)


@st.cache_data(show_spinner=False)
def overlap(output_dir, k, version):
    return reports.overlap_table(report(output_dir), k)


@st.cache_data(show_spinner=False)
def outcomes(output_dir, metric, version):
    return reports.outcomes_table(report(output_dir), metric)


@st.cache_data(show_spinner=False)
def tuning(output_dir):
    """Fusion sweep: the presentation retuning if present, else the original dev sweep."""
    return reports.find_artifact(output_dir, "fusion_tuning_dev.json", PRESENTATION_DIR) or \
        reports.find_fusion_tuning(output_dir)


@st.cache_data(show_spinner=False)
def artifact(output_dir, filename):
    """Any saved experiment JSON (BM25 grid, ablation, latency, analysis); None if not run yet."""
    return reports.find_artifact(output_dir, filename, PRESENTATION_DIR)
