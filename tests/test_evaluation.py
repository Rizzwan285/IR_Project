import csv
import json
from dataclasses import replace
from config import DEFAULTS
from src.base_models import DenseRetriever
from src.data_loader import load_fiqa
from src.evaluation.baselines import build_retriever, run_baselines, save_report
from src.evaluation.visualizations import create_figures


def test_complete_offline_workflow_no_leakage(dataset_dir, encoder, tmp_path):
    corpus, queries, qrels = load_fiqa("test", dataset_dir, False)
    calls = []
    def factory(name, docs, settings):
        calls.append((name, docs))  # Only corpus and config cross this boundary.
        return DenseRetriever(docs, encoder=encoder) if name == "dense" else build_retriever(name, docs, settings)
    report = run_baselines(corpus, queries, qrels, dataset="synthetic", factory=factory, k_values=[1, 10])
    # Three baselines plus two hybrids, each hybrid building BM25 + Dense through the same factory.
    assert [name for name, _ in calls] == ["tfidf", "bm25", "dense", "bm25", "dense", "bm25", "dense"]
    assert all(docs is corpus for _, docs in calls)
    assert [m["model"] for m in report["models"]] == ["tfidf", "bm25", "dense", "hybrid_rrf", "hybrid_weighted"]
    assert all(m["status"] == "success" for m in report["models"])
    assert all(m["metrics"]["Recall@1"] == 1 for m in report["models"])
    assert report["models"][4]["hyperparameters"]["bm25_weight_alpha"] == DEFAULTS.hybrid_alpha
    assert report["models"][3]["family"] == "hybrid" and report["models"][0]["family"] == "baseline"
    json_path, csv_path = save_report(report, tmp_path)
    loaded = json.loads(json_path.read_text())
    assert loaded["evaluated_queries"] == 1
    assert len(list(csv.DictReader(csv_path.open()))) == 5
    # Six standard figures plus the agreement heatmap, each as PNG and SVG.
    assert len(create_figures(loaded, tmp_path / "figures")) == 14
    changed = run_baselines(corpus, queries, {"q1": {"02": 1}}, dataset="synthetic", factory=factory, k_values=[1])
    for before, after in zip(report["models"], changed["models"]):
        assert before["rankings"]["q1"][:1] == after["rankings"]["q1"]
        assert after["metrics"]["Recall@1"] == 0


def test_failure_and_skip_records(corpus, tmp_path):
    def factory(name, docs, settings):
        if name == "dense":
            raise RuntimeError("deliberate offline model failure")
        return build_retriever(name, docs, settings)
    report = run_baselines(corpus, {"q": "bonds"}, {"q": {"01": 1}}, models=["tfidf", "dense", "hybrid_rrf"],
                           factory=factory, max_queries=1)
    # A failing dense component fails its hybrid too, without affecting the lexical baseline.
    assert [r["status"] for r in report["models"]] == ["success", "skipped", "failed", "failed", "skipped"]
    assert report["models"][2]["metrics"] is None
    assert "deliberate offline model failure" in report["models"][3]["error"]
    assert report["documents"] == 4 and report["mode"].startswith("smoke")
    save_report(report, tmp_path)


def test_skip_dense_never_constructs(corpus):
    calls = []
    def factory(name, docs, settings):
        calls.append(name)
        return build_retriever(name, docs, settings)
    report = run_baselines(corpus, {"q": "bonds"}, {"q": {"01": 1}}, skip_dense=True, factory=factory)
    assert calls == ["tfidf", "bm25"]
    assert [m["status"] for m in report["models"][2:]] == ["skipped"] * 3
    assert "Requires the dense component" in report["models"][3]["error"]
