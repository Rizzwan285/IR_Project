"""Exercise the real Streamlit pages offline with a fixture corpus and injected encoder."""
from streamlit.testing.v1 import AppTest
import streamlit as st
from src.base_models import DenseRetriever
from src.evaluation.baselines import build_retriever, run_baselines, save_report
import src.evaluation.baselines as baselines


def test_ui_search_comparison_and_dashboard(dataset_dir, corpus, encoder, monkeypatch, tmp_path):
    st.cache_resource.clear()
    st.cache_data.clear()
    calls = []

    def factory(name, docs, settings):
        calls.append(name)
        return DenseRetriever(docs, encoder=encoder) if name == "dense" else build_retriever(name, docs, settings)

    monkeypatch.setattr(baselines, "build_retriever", factory)
    app = AppTest.from_file("src/ui/app.py", default_timeout=60).run()
    assert not app.exception
    app.sidebar.text_input[0].set_value(str(dataset_dir)).run()
    app.sidebar.text_input[1].set_value(str(tmp_path)).run()

    # --- Search: one selected model only, ranked results rendered.
    app.text_input[0].set_value("bonds")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any("Passage 01" in item.value for item in app.markdown)
    assert calls == ["tfidf"]
    app.button[0].click().run()
    assert calls == ["tfidf"]  # st.cache_resource reuses the prepared index across reruns.

    # --- Empty query is refused rather than searched.
    app.text_input[0].set_value("   ")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.warning
    assert calls == ["tfidf"]

    # --- Comparison: all three models run independently, no fusion.
    app.sidebar.radio[0].set_value("Compare models").run()
    app.text_input[0].set_value("stocks")
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert calls == ["tfidf", "bm25", "dense"]
    assert any("Passage 02" in item.value for item in app.markdown)

    # --- Dataset information reports the real loaded statistics.
    app.sidebar.radio[0].set_value("Dataset information").run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "4"
    assert len(app.dataframe) == 1  # the per-split judgment table

    # --- Dashboard before any benchmark exists: guidance, not fabricated metrics.
    app.sidebar.radio[0].set_value("Evaluation dashboard").run()
    assert not app.exception and not app.error
    assert app.info
    assert not app.dataframe

    report = run_baselines(corpus, {"q": "bonds"}, {"q": {"01": 1}},
                           models=["tfidf"], dataset="synthetic")
    save_report(report, tmp_path)
    st.cache_data.clear()
    app.sidebar.radio[0].set_value("Evaluation dashboard").run()
    assert not app.exception and not app.error
    # Metrics at the selected cutoff, the timing table, and the all-cutoffs table.
    assert len(app.dataframe) == 3
    # bm25 and dense were not requested, so they are flagged instead of scored zero.
    assert len(app.warning) == 2
    assert all("skipped" in item.value for item in app.warning)
    assert app.metric[0].value == "SYNTHETIC"
    st.cache_resource.clear()
    st.cache_data.clear()


def test_dashboard_reports_a_smoke_run_as_a_smoke_run(dataset_dir, corpus, encoder, monkeypatch, tmp_path):
    """A query-subset run must never be presented as a full test-set result."""
    st.cache_resource.clear()
    st.cache_data.clear()
    report = run_baselines(corpus, {"q1": "bonds", "q2": "stocks"}, {"q1": {"01": 1}, "q2": {"02": 1}},
                           models=["tfidf"], dataset="synthetic", max_queries=1)
    assert report["mode"] == "smoke-query-subset-full-corpus"
    save_report(report, tmp_path)
    app = AppTest.from_file("src/ui/app.py", default_timeout=60).run()
    app.sidebar.text_input[1].set_value(str(tmp_path)).run()
    app.sidebar.radio[0].set_value("Evaluation dashboard").run()
    assert not app.exception and not app.error
    assert any("not a full test-set result" in item.value for item in app.warning)
    st.cache_resource.clear()
    st.cache_data.clear()
