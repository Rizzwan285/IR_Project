"""Statistics, explanations, preprocessing helpers and configuration provenance added for the presentation."""
import json
from pathlib import Path
import numpy as np
import pytest
from config import DEFAULTS, ORIGINAL_SETTINGS, PRESENTATION_DIR, PreprocessingConfig
from src.base_models import TfidfRetriever, HybridRetriever, BM25Retriever, DenseRetriever
from src.evaluation.analysis import bootstrap_ci, holm_adjust
from src.preprocessing import TextPreprocessor


def test_holm_matches_a_hand_calculation():
    # sorted p: 0.01 (x4 = 0.04), 0.02 (x3 = 0.06), 0.03 (x2 = 0.06 by monotonicity), 0.5 (x1 = 0.5)
    assert holm_adjust([0.03, 0.01, 0.5, 0.02]) == pytest.approx([0.06, 0.04, 0.5, 0.06])
    assert holm_adjust([0.9, 0.8]) == pytest.approx([1.0, 1.0])  # 0.8 x 2 is capped at 1, step-down keeps it
    with pytest.raises(ValueError):
        holm_adjust([1.5])


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    values = np.random.default_rng(1).random(200)
    first, second = bootstrap_ci(values, seed=3), bootstrap_ci(values, seed=3)
    assert first == second
    assert first["low"] < first["mean"] < first["high"]
    assert bootstrap_ci([0.5] * 10)["low"] == bootstrap_ci([0.5] * 10)["high"] == 0.5
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_tfidf_explanation_adds_up_to_the_cosine(corpus):
    tfidf = TfidfRetriever(corpus)
    for doc, score in tfidf.retrieve("bonds pay interest", 3):
        detail = tfidf.explain_document("bonds pay interest", doc)
        assert detail["score"] == pytest.approx(score, abs=1e-6)


def test_hybrid_explanation_exposes_normalization(corpus, encoder):
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus, encoder=encoder)
    weighted = HybridRetriever(bm25, dense, "weighted", alpha=0.4)
    for row in weighted.explain("bonds", 4):
        if row["lexical_rank"]:
            raw, low, high = row["lexical_score"], row["lexical_min"], row["lexical_max"]
            expected = 1.0 if high == low else (raw - low) / (high - low)
            assert row["lexical_normalized"] == pytest.approx(expected)
            assert row["lexical_contribution"] == pytest.approx(0.4 * expected)
        assert row["lexical_contribution"] + row["semantic_contribution"] == pytest.approx(row["score"])


def test_preprocessing_steps_and_word_normalization():
    pre = TextPreprocessor(PreprocessingConfig(remove_stopwords=True, stemming=True))
    steps = pre.steps("Investors are NOT paying taxes")
    assert steps["lowercased"] == ["investors", "are", "not", "paying", "taxes"]
    assert steps["stopwords_removed"] == ["investors", "paying", "taxes"]
    assert steps["final"] == pre("Investors are NOT paying taxes") == ["investor", "pay", "tax"]
    assert pre.normalize_word("Paying") == "pay" and pre.normalize_word("the") is None


def test_documents_and_queries_use_the_same_preprocessing(corpus):
    config = PreprocessingConfig(remove_stopwords=True, stemming=True)
    bm25 = BM25Retriever(corpus, preprocessing=config)
    tfidf = TfidfRetriever(corpus, preprocessing=config)
    # "Bonds" in the query and "bonds" in the passage meet as the same stemmed index term.
    assert bm25.retrieve("Bond", 1)[0][0] == tfidf.retrieve("Bond", 1)[0][0] == "01"


def test_provenance_table_reflects_config():
    from src.ui import provenance
    rows = {r["Parameter"]: r for r in provenance.rows()}
    assert rows["BM25 k1"]["Final"] == DEFAULTS.bm25_k1 and rows["BM25 k1"]["Original"] == ORIGINAL_SETTINGS.bm25_k1
    assert rows["Weighted fusion alpha"]["Final"] == DEFAULTS.hybrid_alpha
    assert rows["Embedding dimensions"]["Source"] == provenance.PRETRAINED
    assert rows["Encoding batch size"]["Source"] == provenance.ENGINEERING
    assert rows["BM25 epsilon"]["Source"] == provenance.LIBRARY


def test_frozen_config_matches_the_saved_dev_selection():
    """If the dev experiment files are present, config.py must hold exactly what they selected."""
    grid, fusion = PRESENTATION_DIR / "bm25_grid_dev.json", PRESENTATION_DIR / "fusion_tuning_dev.json"
    if not (grid.exists() and fusion.exists()):
        pytest.skip("dev experiment artifacts not present on this machine")
    best = json.loads(grid.read_text())["best"]
    chosen = json.loads(fusion.read_text())["chosen"]
    assert (DEFAULTS.bm25_k1, DEFAULTS.bm25_b) == (best["k1"], best["b"])
    assert DEFAULTS.rrf_k == chosen["rrf_k"] and DEFAULTS.hybrid_alpha == chosen["hybrid_alpha"]
    assert DEFAULTS.fusion_candidate_k == chosen["fusion_candidate_k"]
    assert json.loads(grid.read_text())["split"] == json.loads(fusion.read_text())["split"] == "dev"
