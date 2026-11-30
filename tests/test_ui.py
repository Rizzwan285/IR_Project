"""Exercise the real Streamlit pages offline with a fixture corpus and an injected encoder."""
from streamlit.testing.v1 import AppTest
import streamlit as st
from src.base_models import DenseRetriever
from src.data_loader import load_fiqa
from src.evaluation.baselines import build_retriever, run_baselines, save_report
import pytest
import src.evaluation.baselines as baselines


@pytest.fixture(autouse=True)
def private_mode(monkeypatch):
    """These tests drive the data/report folder inputs, which public deployments hide."""
    monkeypatch.delenv("FINSEARCH_PUBLIC", raising=False)


def _clear():
    st.cache_resource.clear()
    st.cache_data.clear()


def _app(dataset_dir, output_dir):
    app = AppTest.from_file("src/ui/app.py", default_timeout=90).run()
    assert not app.exception
    app.sidebar.text_input[0].set_value(str(dataset_dir)).run()
    app.sidebar.text_input[1].set_value(str(output_dir)).run()
    return app


def _go(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception
    return app


def _html(app):
    return " ".join(item.value for item in app.markdown)


def test_search_and_comparison_pages(dataset_dir, encoder, monkeypatch, tmp_path):
    _clear()
    calls = []

    def factory(name, docs, settings):
        calls.append(name)
        return DenseRetriever(docs, encoder=encoder) if name == "dense" else build_retriever(name, docs, settings)

    monkeypatch.setattr(baselines, "build_retriever", factory)
    app = _go(_app(dataset_dir, tmp_path), "Search")

    # --- One selected model only; ranked results rendered with highlighted query words.
    app.session_state["search_models"] = "tfidf"
    app.main.text_input[0].set_value("bonds")
    app.main.button[0].click().run()
    assert not app.exception and not app.error
    assert "Passage 01" in _html(app) and "<mark>bonds</mark>" in _html(app)
    assert calls == ["tfidf"]
    app.main.button[0].click().run()
    assert calls == ["tfidf"]  # st.cache_resource reuses the prepared index across reruns.

    # --- Regression: a new question must never sit above the previous question's results.
    # Committing the text (Enter) re-runs the search, and the results name the question they answer.
    app.main.text_input[0].set_value("stocks").run()
    assert not app.exception and not app.error
    assert "“stocks”" in _html(app) and "“bonds”" not in _html(app)
    first = next(item.value for item in app.markdown if 'class="fs-hit' in item.value)
    assert "Passage 02" in first

    # --- Empty query is refused rather than searched.
    app.main.text_input[0].set_value("   ")
    app.main.button[0].click().run()
    assert not app.exception and not app.error and app.warning
    assert calls == ["tfidf"]

    # --- A hybrid reuses the cached BM25 and Dense components and shows its score breakdown.
    app.session_state["search_models"] = "hybrid_weighted"
    app.main.text_input[0].set_value("bonds")
    app.main.button[0].click().run()
    assert not app.exception and not app.error
    assert calls == ["tfidf", "bm25", "dense"]
    assert "BM25 #1" in _html(app) and "Dense #1" in _html(app)

    # --- Comparison: several models side by side plus their agreement; no new index is built.
    _go(app, "Compare models")
    app.main.text_input[0].set_value("stocks")
    app.main.button[0].click().run()
    assert not app.exception and not app.error
    assert calls == ["tfidf", "bm25", "dense"]
    assert "Passage 02" in _html(app)
    assert "Found by every model" in _html(app)
    assert app.dataframe  # the rank-agreement table
    _clear()


def test_overview_methods_and_dataset_pages(dataset_dir, tmp_path):
    _clear()
    app = _app(dataset_dir, tmp_path)
    # Overview without a report still tells the story, without inventing results.
    assert "FinSearch" in _html(app) and "Results at a glance" not in _html(app)

    _go(app, "Methods")
    assert len(app.tabs) == 3 and app.get("latex")

    _go(app, "Dataset information")
    assert not app.error
    assert app.metric[0].value == "4"
    assert len(app.dataframe) == 1  # the per-split judgment table
    assert "What a judged example looks like" in _html(app)
    _clear()


def test_dashboard_explorer_and_overview_with_a_report(dataset_dir, encoder, monkeypatch, tmp_path):
    _clear()
    app = _go(_app(dataset_dir, tmp_path), "Evaluation dashboard")
    # Before any benchmark exists: guidance, not fabricated metrics.
    assert app.info or "No benchmark report" in _html(app)
    assert not app.dataframe

    def factory(name, docs, settings):
        return DenseRetriever(docs, encoder=encoder) if name == "dense" else build_retriever(name, docs, settings)

    corpus, queries, qrels = load_fiqa("test", dataset_dir, False)
    save_report(run_baselines(corpus, queries, qrels, models=["tfidf", "bm25", "dense", "hybrid_weighted"],
                              dataset="synthetic", factory=factory), tmp_path)
    _clear()
    _go(app, "Evaluation dashboard")
    assert not app.error
    assert "SYNTHETIC" in _html(app)
    assert len(app.tabs) == 7
    # hybrid_rrf was not requested, so it is flagged instead of scored zero.
    assert len(app.warning) == 1 and "skipped" in app.warning[0].value
    assert len(app.dataframe) >= 4  # metrics, all-cutoffs, significance, timing

    _go(app, "Query explorer")
    assert not app.error
    assert "Passage 01" in _html(app) and "Judged relevant" in _html(app)
    assert "Answer key" in _html(app)

    _go(app, "Overview")
    assert "Results at a glance" in _html(app)
    _clear()


def test_dashboard_reports_a_smoke_run_as_a_smoke_run(dataset_dir, corpus, tmp_path):
    """A query-subset run must never be presented as a full test-set result."""
    _clear()
    report = run_baselines(corpus, {"q1": "bonds", "q2": "stocks"}, {"q1": {"01": 1}, "q2": {"02": 1}},
                           models=["tfidf"], dataset="synthetic", max_queries=1)
    assert report["mode"] == "smoke-query-subset-full-corpus"
    save_report(report, tmp_path)
    app = _go(_app(dataset_dir, tmp_path), "Evaluation dashboard")
    assert not app.error
    assert any("not a full test-set result" in item.value for item in app.warning)
    _clear()
