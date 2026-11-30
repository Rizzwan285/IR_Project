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
    assert len(calls) == 3 and all(docs is corpus for _, docs in calls)
    assert all(m["status"] == "success" for m in report["models"])
    assert all(m["metrics"]["Recall@1"] == 1 for m in report["models"])
    json_path, csv_path = save_report(report, tmp_path)
    loaded = json.loads(json_path.read_text())
    assert loaded["evaluated_queries"] == 1
    assert len(list(csv.DictReader(csv_path.open()))) == 3
    assert len(create_figures(loaded, tmp_path / "figures")) == 12
    changed = run_baselines(corpus, queries, {"q1": {"02": 1}}, dataset="synthetic", factory=factory, k_values=[1])
    for before, after in zip(report["models"], changed["models"]):
        assert before["rankings"]["q1"][:1] == after["rankings"]["q1"]
        assert after["metrics"]["Recall@1"] == 0


def test_failure_and_skip_records(corpus, tmp_path):
    def factory(name, docs, settings):
        if name == "dense":
            raise RuntimeError("deliberate offline model failure")
        return build_retriever(name, docs, settings)
    report = run_baselines(corpus, {"q": "bonds"}, {"q": {"01": 1}}, models=["tfidf", "dense"],
                           factory=factory, max_queries=1)
    assert [r["status"] for r in report["models"]] == ["success", "skipped", "failed"]
    assert report["models"][2]["metrics"] is None
    assert report["documents"] == 4 and report["mode"].startswith("smoke")
    save_report(report, tmp_path)


def test_skip_dense_never_constructs(corpus):
    calls = []
    def factory(name, docs, settings):
        calls.append(name)
        return build_retriever(name, docs, settings)
    report = run_baselines(corpus, {"q": "bonds"}, {"q": {"01": 1}}, skip_dense=True, factory=factory)
    assert calls == ["tfidf", "bm25"]
    assert report["models"][2]["status"] == "skipped"
