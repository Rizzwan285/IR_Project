"""The dashboard's data layer, exercised without Streamlit or a real benchmark run."""
import json
import pytest
from src.ui import report_service as reports

REPORT = {
    "dataset": "synthetic", "split": "test", "documents": 4, "evaluated_queries": 2,
    "available_evaluable_queries": 2, "mode": "full-split-full-corpus", "k_values": [1, 3, 10],
    "created_at_utc": "2026-01-01T00:00:00+00:00", "metric_policy": "binary macro",
    "timing_definition": "perf_counter", "environment": {"python": "3.12.3", "hardware": {"cpu_model": "x86"}},
    "models": [
        {"model": "tfidf", "status": "success", "checkpoint": "TfidfVectorizer",
         "preprocessing": {"lowercase": True}, "hyperparameters": {"norm": "l2"},
         "initialization_seconds": 1.5, "retrieval_seconds": 0.2, "embedding_cache_hit": False,
         "query_latency_mean_ms": 100.0, "query_latency_median_ms": 90.0, "query_latency_p95_ms": 140.0,
         "metrics": {f"{family}@{k}": 0.1 * i for i, family in enumerate(reports.FAMILIES, 1) for k in (1, 3, 10)}},
        {"model": "bm25", "status": "failed", "error": "RuntimeError: index unavailable", "metrics": None},
        {"model": "dense", "status": "skipped", "error": "Disabled with --skip-dense", "metrics": None},
    ],
}


def write(tmp_path, report=REPORT, name="baseline_eval.json"):
    (tmp_path / name).write_text(json.dumps(report), encoding="utf-8")
    return tmp_path


def test_missing_report_returns_none(tmp_path):
    assert reports.load_report(tmp_path) is None


def test_load_report_roundtrip(tmp_path):
    assert reports.load_report(write(tmp_path))["dataset"] == "synthetic"


@pytest.mark.parametrize("mutate", [
    lambda r: r.pop("evaluated_queries"),
    lambda r: r.pop("models"),
    lambda r: r.update(k_values=[]),
])
def test_invalid_reports_are_rejected(tmp_path, mutate):
    report = json.loads(json.dumps(REPORT))
    mutate(report)
    with pytest.raises(ValueError):
        reports.load_report(write(tmp_path, report))


def test_non_object_report_is_rejected(tmp_path):
    (tmp_path / "baseline_eval.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        reports.load_report(tmp_path)


def test_only_successful_models_reach_the_tables():
    assert [m["model"] for m in reports.successful_models(REPORT)] == ["tfidf"]
    unavailable = reports.unavailable_models(REPORT)
    assert [row["status"] for row in unavailable] == ["failed", "skipped"]
    assert "index unavailable" in unavailable[0]["reason"]
    # Failed and skipped models must never be presented as a zero score.
    assert "BM25" not in reports.metrics_table(REPORT, 10).index
    assert "Dense" not in reports.curve_table(REPORT, "nDCG").columns


def test_metrics_table_has_one_column_per_family():
    table = reports.metrics_table(REPORT, 3)
    assert list(table.columns) == list(reports.FAMILIES)
    assert table.index.tolist() == ["TF-IDF"]
    assert table.loc["TF-IDF", "Precision"] == pytest.approx(0.1)
    assert table.loc["TF-IDF", "nDCG"] == pytest.approx(0.6)


def test_curve_table_is_indexed_by_cutoff():
    curve = reports.curve_table(REPORT, "MAP")
    assert curve.index.tolist() == [1, 3, 10]
    assert curve.index.name == "k"
    assert curve["TF-IDF"].tolist() == pytest.approx([0.5, 0.5, 0.5])


def test_unevaluated_cutoff_and_unknown_family_raise():
    with pytest.raises(ValueError):
        reports.metrics_table(REPORT, 5)
    with pytest.raises(ValueError):
        reports.curve_table(REPORT, "Accuracy")


def test_timing_keeps_initialization_separate_from_latency():
    timing = reports.timing_table(REPORT)
    assert timing.loc["TF-IDF", "Initialization (s)"] == pytest.approx(1.5)
    assert timing.loc["TF-IDF", "p95 latency (ms)"] == pytest.approx(140.0)
    assert bool(timing.loc["TF-IDF", "Cached embeddings"]) is False


def test_full_metrics_table_covers_every_family_and_cutoff():
    table = reports.full_metrics_table(REPORT)
    assert table.shape == (1, len(reports.FAMILIES) * 3)
    assert "nDCG@10" in table.columns


def test_default_cutoff_prefers_ten_then_falls_back():
    assert reports.default_cutoff(REPORT) == 10
    assert reports.default_cutoff({**REPORT, "k_values": [1, 5]}) == 5


def test_run_configuration_exposes_provenance():
    configuration = reports.run_configuration(REPORT)
    assert configuration["Split"] == "test"
    assert configuration["Mode"] == "full-split-full-corpus"
    assert configuration["CPU"] == "x86"


def test_model_cards_include_unavailable_models():
    cards = reports.model_cards(REPORT)
    assert [card["status"] for card in cards] == ["success", "failed", "skipped"]
    assert cards[0]["checkpoint"] == "TfidfVectorizer"
