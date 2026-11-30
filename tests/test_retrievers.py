import numpy as np
import pytest
from scipy.sparse import issparse
from src.base_models import TfidfRetriever, BM25Retriever, DenseRetriever


@pytest.fixture(params=["tfidf", "bm25", "dense"])
def retriever(request, corpus, encoder):
    return {"tfidf": lambda: TfidfRetriever(corpus), "bm25": lambda: BM25Retriever(corpus),
            "dense": lambda: DenseRetriever(corpus, encoder=encoder)}[request.param]()


def test_rankings_and_reuse(retriever):
    hits = retriever.retrieve("bonds", 100)
    assert hits[0][0] == "01"
    assert len(hits) == 4
    assert len({d for d, _ in hits}) == 4
    assert hits == sorted(hits, key=lambda x: (-x[1], x[0]))
    assert retriever.retrieve("bonds", 100) == hits
    assert retriever.retrieve("  ", 5) == []


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "2", None])
def test_invalid_k(retriever, k):
    with pytest.raises(ValueError):
        retriever.retrieve("", k)


@pytest.mark.parametrize("cls", [TfidfRetriever, BM25Retriever])
def test_unknown_terms_and_empty_corpus(cls, corpus):
    assert cls(corpus).retrieve("zzzzunknown") == []
    assert cls({}).retrieve("bonds") == []
    assert cls({"x": {"text": "", "title": ""}}).retrieve("bonds") == []


def test_tfidf_sparse_no_refit(corpus, monkeypatch):
    model = TfidfRetriever(corpus)
    assert issparse(model.doc_matrix)
    monkeypatch.setattr(model.vectorizer, "fit_transform", lambda *a: pytest.fail("refitted"))
    assert model.retrieve("bonds")[0][0] == "01"


def test_ties(encoder):
    corpus = {"z": {"text": "bonds"}, "a": {"text": "bonds"}}
    for model in (TfidfRetriever(corpus), BM25Retriever(corpus), DenseRetriever(corpus, encoder=encoder)):
        assert [d for d, _ in model.retrieve("bonds")] == ["a", "z"]


def test_dense_cache_identity_and_invalidation(corpus, encoder, tmp_path):
    kwargs = dict(encoder=encoder, cache_dir=tmp_path, cache_identity="mock-v1", batch_size=2)
    first = DenseRetriever(corpus, **kwargs)
    assert len(encoder.calls) == 2
    assert first.embeddings.dtype == np.float32
    second = DenseRetriever(corpus, **kwargs)
    assert second.cache_hit and len(encoder.calls) == 2
    assert first.retrieve("bonds") == second.retrieve("bonds")
    calls = len(encoder.calls)
    corpus["01"]["text"] = "stocks"
    assert not DenseRetriever(corpus, **kwargs).cache_hit
    assert len(encoder.calls) == calls + 2
    assert not DenseRetriever(corpus, **{**kwargs, "model_name": "other"}).cache_hit
    with pytest.raises(ValueError, match="cache_identity"):
        DenseRetriever(corpus, encoder=encoder, cache_dir=tmp_path)


def test_dense_cache_corruption_rebuild(corpus, encoder, tmp_path):
    args = dict(encoder=encoder, cache_dir=tmp_path, cache_identity="mock")
    DenseRetriever(corpus, **args)
    next(tmp_path.glob("*.npz")).write_bytes(b"broken")
    assert not DenseRetriever(corpus, **args).cache_hit
