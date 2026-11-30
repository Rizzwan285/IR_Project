"""Per-query analysis: randomization test, wins/ties/losses, overlap, headline and dev-only tuning."""
import json
import pytest
from src.base_models import DenseRetriever
from src.data_loader import load_fiqa
from src.evaluation import analysis, tune_fusion
from src.evaluation.baselines import build_retriever, run_baselines, save_report
from src.ui import report_service as reports


def test_randomization_test_identical_and_clear_differences():
    assert analysis.paired_randomization_test([0.2, 0.5, 0.1], [0.2, 0.5, 0.1]) == (0.0, 1.0)
    diff, p = analysis.paired_randomization_test([1.0] * 20, [0.0] * 20, trials=2000)
    assert diff == pytest.approx(1.0)
    assert p < 0.001
    noisy_a, noisy_b = [0.1, 0.9, 0.4, 0.6], [0.9, 0.1, 0.6, 0.4]
    assert analysis.paired_randomization_test(noisy_a, noisy_b)[1] > 0.5
    assert analysis.paired_randomization_test(noisy_a, noisy_b, seed=3) == \
        analysis.paired_randomization_test(noisy_a, noisy_b, seed=3)
    with pytest.raises(ValueError):
        analysis.paired_randomization_test([], [])


def _report():
    def row(name, scores, rankings):
        return {"model": name, "status": "success", "metrics": {"nDCG@10": sum(scores) / len(scores)},
                "per_query": {q: {"nDCG@10": s} for q, s in zip(("q1", "q2", "q3"), scores)},
                "rankings": rankings}
    return {"query_ids": ["q1", "q2", "q3"], "k_values": [10], "models": [
        row("bm25", [1.0, 0.0, 0.5], {"q1": [["a", 3], ["b", 2]], "q2": [["c", 1]], "q3": [["d", 1]]}),
        row("dense", [0.0, 0.0, 1.0], {"q1": [["a", 0.9], ["x", 0.8]], "q2": [["c", 1]], "q3": [["e", 1]]}),
        {"model": "tfidf", "status": "failed", "metrics": None},
    ]}


def test_wins_ties_losses_and_pairs_only_successful_models():
    rows = analysis.significance_rows(_report(), "nDCG@10", trials=200)
    assert len(rows) == 1
    assert (rows[0]["a_wins"], rows[0]["ties"], rows[0]["b_wins"]) == (1, 1, 1)


def test_overlap_matrix_is_symmetric_with_unit_diagonal():
    matrix = analysis.overlap_matrix(_report(), k=2)
    assert matrix["bm25"]["bm25"] == 1.0
    # q1: {a,b} vs {a,x} = 1/3; q2: identical = 1; q3: disjoint = 0
    assert matrix["bm25"]["dense"] == pytest.approx((1 / 3 + 1 + 0) / 3)
    assert matrix["bm25"]["dense"] == matrix["dense"]["bm25"]


def test_headline_and_tables_use_labels_and_computed_gains():
    report = _report()
    head = reports.headline({**report, "k_values": [10]})
    assert head["best"] == "bm25" and head["gain_over"]["dense"] == pytest.approx(0.5 / (1 / 3) - 1)
    table = reports.significance_table(report, "nDCG@10", trials=200)
    assert table.loc[0, "Comparison"] == "BM25 vs Dense"
    assert list(reports.overlap_table(report, 2).columns) == ["BM25", "Dense"]
    assert reports.outcomes_table(report).loc["q3", "Dense"] == 1.0


def test_fusion_is_tuned_on_dev_and_refuses_test(dataset_dir, encoder, tmp_path):
    def factory(name, docs, settings):
        return DenseRetriever(docs, encoder=encoder) if name == "dense" else build_retriever(name, docs, settings)

    for split in ("dev", "test"):
        corpus, queries, qrels = load_fiqa(split, dataset_dir, False)
        report = run_baselines(corpus, queries, qrels, split=split, models=["bm25", "dense"], factory=factory,
                               dataset="synthetic")
        save_report(report, tmp_path / split)
    output = tmp_path / "tuning.json"
    tune_fusion.main(["--dev-report", str(tmp_path / "dev" / "baseline_eval.json"),
                      "--data-dir", str(dataset_dir), "--output", str(output)])
    tuning = json.loads(output.read_text())
    assert tuning["split"] == "dev" and set(tuning["chosen"]) == {"rrf_k", "hybrid_alpha"}
    assert len(tuning["weighted_grid"]) == len(tune_fusion.ALPHAS)
    weighted, rrf = reports.fusion_curves(tuning)
    assert weighted["alpha"].tolist() == list(tune_fusion.ALPHAS)
    with pytest.raises(SystemExit):
        tune_fusion.main(["--dev-report", str(tmp_path / "test" / "baseline_eval.json"),
                          "--data-dir", str(dataset_dir), "--output", str(output)])
