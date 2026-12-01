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
    # Every result has a score explanation whose term contributions are listed.
    assert app.expander and "cosine similarity" in _html(app)
    app.main.button[0].click().run()
    assert calls == ["tfidf"]  # st.cache_resource reuses the prepared index across reruns.

    # --- Regression: a new question must never sit above the previous question's results.
    app.main.text_input[0].set_value("stocks").run()
    assert not app.exception and not app.error
    assert '"stocks"' in _html(app) and '"bonds"' not in _html(app)
    first = next(item.value for item in app.markdown if 'class="fs-hit' in item.value)
    assert "Passage 02" in first

    # --- A judged benchmark question marks its relevant passage.
    app.main.text_input[0].set_value("bonds").run()
    assert "judged relevant" in _html(app) and "test question #q1" in _html(app)

    # --- Empty query is refused rather than searched.
    app.main.text_input[0].set_value("   ")
    app.main.button[0].click().run()
    assert not app.exception and not app.error and app.warning
    assert calls == ["tfidf"]

    # --- BM25 explains each term's contribution.
    app.session_state["search_models"] = "bm25"
    app.main.text_input[0].set_value("bonds")
    app.main.button[0].click().run()
    assert not app.exception and not app.error and "BM25 adds one contribution per query term" in _html(app)

    # --- A hybrid reuses the cached BM25 and Dense components and shows its score breakdown.
    app.session_state["search_models"] = "hybrid_weighted"
    app.main.text_input[0].set_value("bonds")
    app.main.button[0].click().run()
    assert not app.exception and not app.error
    assert calls == ["tfidf", "bm25", "dense"]
    assert "normalized BM25" in _html(app) and "fs-stack" in _html(app)

    # --- Comparison: several models side by side plus their agreement; no new index is built.
    _go(app, "Compare models")
    app.main.text_input[0].set_value("stocks")
    app.main.button[0].click().run()
    assert not app.exception and not app.error
    assert calls == ["tfidf", "bm25", "dense"]
    assert "Passage 02" in _html(app) and "BM25 #1" in _html(app)
    assert "found by every model" in _html(app)
    assert app.dataframe  # the rank-agreement table
    _clear()


def test_overview_methods_and_dataset_pages(dataset_dir, tmp_path):
    _clear()
    app = _app(dataset_dir, tmp_path)
    # Overview without a report still tells the story, without inventing results.
    assert "FinSearch" in _html(app) and "Results at a glance" not in _html(app)

    _go(app, "Methods")
    assert len(app.tabs) == 3 and app.get("latex")
    assert "Main limitation" in _html(app) or any("Main limitation" in m.value for m in app.markdown)

    _go(app, "Dataset information")
    assert not app.error
    assert "4" in _html(app) and "passages" in _html(app)
    assert len(app.dataframe) == 1  # the per-split judgment table
    assert "What a judged example looks like" in _html(app)
    _clear()


def test_presentation_sections_render_without_artifacts(dataset_dir, tmp_path):
    """Every section draws (or explains what is missing) even before any experiment has run."""
    _clear()
    app = _go(_app(dataset_dir, tmp_path), "Presentation")
    for index in range(16):
        app.session_state["presentation_section"] = index
        app.run()
        assert not app.exception, (index, app.exception)
        assert not app.error, (index, [e.value for e in app.error])
        assert f"Section {index + 1}" in _html(app)
    # Next / Previous move one section and the progress bar follows.
    app.session_state["presentation_section"] = 0
    app.run()
    next(b for b in app.button if b.label == "Next").click().run()
    assert app.session_state["presentation_section"] == 1
    _clear()


def test_presentation_demo_button_opens_compare_and_keeps_the_section(dataset_dir, encoder, monkeypatch, tmp_path):
    _clear()

    def factory(name, docs, settings):
        return DenseRetriever(docs, encoder=encoder) if name == "dense" else build_retriever(name, docs, settings)

    monkeypatch.setattr(baselines, "build_retriever", factory)
    scores = {"tfidf": 0.0, "bm25": 1.0, "dense": 0.0, "hybrid_rrf": 0.5, "hybrid_weighted": 0.5}
    demo = {"lexical": {"query_id": "q1", "text": "bonds", **scores}}
    (tmp_path / "analysis_test.json").write_text(__import__("json").dumps({"demo_queries": demo}))
    app = _go(_app(dataset_dir, tmp_path), "Presentation")
    app.session_state["presentation_section"] = 9
    app.run()
    assert "Section 10" in _html(app)
    next(b for b in app.button if b.label == "Open in Compare models").click().run()
    assert not app.exception and not app.error
    assert app.session_state["page"] == "Compare models"
    assert "Passage 01" in _html(app) and "judged relevant" in _html(app)
    next(b for b in app.button if b.label == "Back to the presentation").click().run()
    assert app.session_state["page"] == "Presentation" and app.session_state["presentation_section"] == 9
    assert "Section 10" in _html(app)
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
    assert len(app.dataframe) >= 4  # metrics, all-cutoffs, significance, provenance

    _go(app, "Query explorer")
    assert not app.error
    assert "Passage 01" in _html(app) and "judged relevant" in _html(app)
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
