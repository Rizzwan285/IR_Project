"""Cached, Streamlit-aware access to the corpus, retrievers and saved reports.

Model factories are looked up on the ``baselines`` module at call time (not imported by
name) so tests can inject an offline encoder. Hybrids reuse the cached BM25 and Dense
retrievers instead of building second copies of either index.
"""
from pathlib import Path
import streamlit as st
import src.evaluation.baselines as baselines
from config import DEFAULTS
from src.data_loader import load_corpus, load_judgments
from src.inspect_dataset import summarize_dataset
from src.ui import report_service as reports
from src.ui.search_service import SearchService


@st.cache_resource(show_spinner="Loading the 57,638-passage FiQA collection…")
def corpus(data_dir):
    return load_corpus(data_dir)


@st.cache_resource(show_spinner="Preparing the retrieval model — a few seconds once, then cached for every query…")
def retriever(name, data_dir):
    if name in baselines.HYBRID_NAMES:
        return baselines.build_hybrid(name, retriever("bm25", data_dir), retriever("dense", data_dir), DEFAULTS)
    return baselines.build_retriever(name, corpus(data_dir), DEFAULTS)


def service(name, data_dir):
    return SearchService(corpus(data_dir), retriever(name, data_dir), name)


@st.cache_resource(show_spinner="Loading judged questions…")
def judgments(split, data_dir):
    return load_judgments(split, corpus(data_dir), data_dir)


@st.cache_data(show_spinner="Inspecting the dataset…")
def summary(data_dir):
    return summarize_dataset(data_dir)


def stamp(output_dir, filename="baseline_eval.json"):
    path = Path(output_dir) / filename
    return path.stat().st_mtime_ns if path.exists() else None


@st.cache_resource(show_spinner="Reading the benchmark report…")
def _report(output_dir, version):
    return reports.load_report(output_dir)


def report(output_dir):
    """Read-only shared report (cache_resource: a 30 MB report is not copied per rerun)."""
    return _report(output_dir, stamp(output_dir))


@st.cache_data(show_spinner="Running paired randomization tests (10,000 permutations per pair)…")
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
    return reports.find_fusion_tuning(output_dir)
