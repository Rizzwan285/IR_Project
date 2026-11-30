"""Fusion arithmetic checked by hand, plus the shared retriever contract for hybrids."""
import pytest
from src.base_models import BM25Retriever, DenseRetriever, HybridRetriever
from src.base_models.hybrid import fuse, lexical_candidates, min_max, rrf_scores, weighted_scores


def test_rrf_matches_hand_calculation():
    lexical = [("a", 9.0), ("b", 5.0)]
    semantic = [("b", 0.9), ("c", 0.8)]
    scores = rrf_scores((lexical, semantic), rrf_k=1)
    assert scores["a"] == pytest.approx(1 / 2)
    assert scores["b"] == pytest.approx(1 / 3 + 1 / 2)
    assert scores["c"] == pytest.approx(1 / 3)
    assert [d for d, _ in fuse("rrf", lexical, semantic, rrf_k=1)] == ["b", "a", "c"]


def test_min_max_and_constant_lists():
    assert min_max([("a", 3.0), ("b", 1.0), ("c", 2.0)]) == {"a": 1.0, "b": 0.0, "c": 0.5}
    assert min_max([("a", 7.0), ("b", 7.0)]) == {"a": 1.0, "b": 1.0}
    assert min_max([]) == {}


def test_weighted_fusion_is_a_convex_mix_with_missing_as_zero():
    lexical = [("a", 10.0), ("b", 0.5)]
    semantic = [("b", 0.9), ("c", 0.1)]
    scores = weighted_scores((lexical, semantic), (0.3, 0.7))
    assert scores["a"] == pytest.approx(0.3 * 1.0)          # missing from dense -> 0
    assert scores["b"] == pytest.approx(0.3 * 0.0 + 0.7 * 1.0)
    assert scores["c"] == pytest.approx(0.7 * 0.0)
    # alpha = 0 reproduces the dense order; alpha = 1 the lexical order.
    assert [d for d, _ in fuse("weighted", lexical, semantic, alpha=0.0)][:2] == ["b", "a"]
    assert [d for d, _ in fuse("weighted", lexical, semantic, alpha=1.0)][0] == "a"


def test_zero_score_lexical_hits_are_not_candidates():
    assert lexical_candidates([("a", 2.0), ("b", 0.0), ("c", -1.0)]) == [("a", 2.0)]
    fused = fuse("rrf", [("a", 2.0), ("z", 0.0)], [("b", 0.5)], rrf_k=60)
    assert "z" not in dict(fused)


def test_fusion_ties_break_by_ascending_id():
    fused = fuse("rrf", [("b", 1.0)], [("a", 1.0)], rrf_k=60)
    assert [d for d, _ in fused] == ["a", "b"]


@pytest.mark.parametrize("bad", [dict(method="sum"), dict(alpha=1.5), dict(alpha=-0.1)])
def test_invalid_fusion_settings_raise(bad):
    params = {"method": "weighted", "alpha": 0.3, **bad}
    with pytest.raises(ValueError):
        fuse(params.pop("method"), [("a", 1.0)], [("a", 1.0)], **params)


@pytest.fixture(params=["rrf", "weighted"])
def hybrid(request, corpus, encoder):
    return HybridRetriever(BM25Retriever(corpus), DenseRetriever(corpus, encoder=encoder), request.param,
                           alpha=0.3, rrf_k=5, candidate_k=10)


def test_hybrid_follows_the_retriever_contract(hybrid):
    hits = hybrid.retrieve("bonds", 10)
    assert hits[0][0] == "01"
    assert len({d for d, _ in hits}) == len(hits)
    assert hits == sorted(hits, key=lambda h: (-h[1], h[0]))
    assert hybrid.retrieve("bonds", 1) == hits[:1]
    assert hybrid.retrieve("   ", 5) == []
    with pytest.raises(ValueError):
        hybrid.retrieve("bonds", 0)


def test_explain_matches_retrieve_and_contributions_add_up(hybrid):
    rows = hybrid.explain("bonds interest", 4)
    assert [(r["document_id"], r["score"]) for r in rows] == hybrid.retrieve("bonds interest", 4)
    for row in rows:
        assert row["lexical_contribution"] + row["semantic_contribution"] == pytest.approx(row["score"])
    assert rows[0]["lexical_rank"] == 1 and rows[0]["semantic_rank"] == 1


def test_hybrid_rejects_bad_configuration(corpus, encoder):
    lexical, semantic = BM25Retriever(corpus), DenseRetriever(corpus, encoder=encoder)
    for kwargs in (dict(method="max"), dict(alpha=2.0), dict(candidate_k=0), dict(rrf_k=0)):
        with pytest.raises(ValueError):
            HybridRetriever(lexical, semantic, **{"method": "rrf", **kwargs})
