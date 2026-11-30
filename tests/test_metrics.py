import math
import pytest
from src.evaluation.metrics import evaluate_rankings


def test_hand_calculated_multiple_relevant():
    # relevant ranks 2, 4; third relevant passage not retrieved.
    qrels = {"q": {"b": 1, "d": 1, "e": 1}}
    hits = {"q": [("a", 4.), ("b", 3.), ("c", 2.), ("d", 1.)]}
    metrics, _, _ = evaluate_rankings(qrels, hits, [1, 2, 4, 10])
    assert metrics["Precision@4"] == .5
    assert metrics["Recall@4"] == pytest.approx(2 / 3)
    assert metrics["F1@4"] == pytest.approx(4 / 7)
    assert metrics["MRR@4"] == .5
    assert metrics["MAP@4"] == pytest.approx((.5 + .5) / 3)
    assert metrics["MAP@2"] == pytest.approx(.5 / 3)
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3) + .5)
    assert metrics["nDCG@4"] == pytest.approx(expected)
    assert metrics["Precision@10"] == .2
    assert metrics["MRR@1"] == 0


def test_macro_empty_and_identical_namespaces():
    qrels = {"same": {"same": 1}, "empty": {"a": 1}, "excluded": {"b": 0}}
    macro, per, excluded = evaluate_rankings(qrels, {"same": [("same", 1.)]}, [1])
    assert all(value == .5 for value in macro.values())
    assert all(value == 0 for value in per["empty"].values())
    assert excluded == ["excluded"]


def test_zero_hits_and_tie_order():
    macro, _, _ = evaluate_rankings({"q": {"a": 1}}, {"q": [("a", 0.), ("z", 0.)]}, [1])
    assert macro["nDCG@1"] == 1  # Trec evaluator must respect ascending-ID tie order.
    macro, _, _ = evaluate_rankings({"q": {"a": 1}}, {"q": [("x", 1.)]}, [1])
    assert all(v == 0 for v in macro.values())


@pytest.mark.parametrize("qrels", [{}, {"q": {}}, {"q": {"d": 2}}, {"q": {"d": "1"}}])
def test_invalid_qrels(qrels):
    with pytest.raises(ValueError):
        evaluate_rankings(qrels, {}, [1])


def test_duplicates_unsorted_and_invalid_cutoffs():
    for hits in [[("d", 2.), ("d", 1.)], [("a", 1.), ("b", 2.)]]:
        with pytest.raises(ValueError):
            evaluate_rankings({"q": {"d": 1}}, {"q": hits}, [1])
    for ks in ([], [0], [True], [1.2]):
        with pytest.raises(ValueError):
            evaluate_rankings({"q": {"d": 1}}, {}, ks)
