"""The inverted-index BM25 must reproduce rank_bm25.BM25Okapi exactly, plus robustness edge cases."""
import random
import numpy as np
import pytest
from config import PreprocessingConfig
from src.base_models.bm25 import BM25Retriever, InvertedBM25

WORDS = ["loan", "mortgage", "tax", "ira", "roth", "stock", "the", "a", "pay", "early", "bond", "401k", "not"] * 3 + \
        [f"rare{i}" for i in range(40)]


@pytest.fixture(scope="module")
def random_corpus():
    rng = random.Random(7)
    corpus = {f"d{i:03}": {"title": "", "text": " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 40)))}
              for i in range(300)}
    corpus["empty1"] = {"title": "", "text": ""}  # empty passages exist in FiQA
    return corpus


QUERIES = ["the loan", "pay pay early mortgage", "rare3 tax", "a a a the", "401k roth ira", "not a bond"]


@pytest.mark.parametrize("k1,b,epsilon", [(1.5, 0.75, 0.25), (0.5, 0.0, 0.25), (3.0, 0.25, 0.0), (1.0, 0.5, 0.5)])
def test_scores_are_bit_identical_to_rank_bm25(random_corpus, k1, b, epsilon):
    fast = BM25Retriever(random_corpus, k1=k1, b=b, epsilon=epsilon)
    reference = BM25Retriever(random_corpus, k1=k1, b=b, epsilon=epsilon, engine="rank_bm25")
    for query in QUERIES:
        assert np.array_equal(fast.scores(query), reference.scores(query)), query
        assert fast.retrieve(query, 50) == reference.retrieve(query, 50)


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning")
def test_b_equal_one_scores_empty_passages_zero_instead_of_nan(random_corpus):
    fast = BM25Retriever(random_corpus, k1=1.2, b=1.0)
    reference = BM25Retriever(random_corpus, k1=1.2, b=1.0, engine="rank_bm25")
    scores, ref = fast.scores("the loan"), reference.scores("the loan")
    empty = fast.doc_ids.index("empty1")
    assert scores[empty] == 0.0 and np.isnan(ref[empty])
    finite = ~np.isnan(ref)
    assert np.array_equal(scores[finite], ref[finite])


def test_set_parameters_equals_a_fresh_index(random_corpus):
    tokens = [doc["text"].split() for _, doc in sorted(random_corpus.items())]
    index = InvertedBM25(tokens, 1.5, 0.75, 0.25)
    index.set_parameters(0.9, 0.3)
    fresh = InvertedBM25(tokens, 0.9, 0.3, 0.25)
    assert np.array_equal(index.get_scores(["loan", "tax"]), fresh.get_scores(["loan", "tax"]))


def test_term_contributions_add_up_and_count_repeated_query_terms(random_corpus):
    bm25 = BM25Retriever(random_corpus)
    query = "pay pay early mortgage unknownword"
    for doc, score in bm25.retrieve(query, 5):
        detail = bm25.explain_document(query, doc)
        assert detail["score"] == pytest.approx(score, abs=1e-12)
        pay = next(t for t in detail["terms"] if t["term"] == "pay")
        assert pay["query_count"] == 2
        assert next(t for t in detail["terms"] if t["term"] == "unknownword")["idf"] is None
    with pytest.raises(KeyError):
        bm25.explain_document(query, "missing-id")


def test_common_words_get_the_epsilon_idf_floor(random_corpus):
    bm25 = BM25Retriever(random_corpus)
    index = bm25.index
    column = index.vocabulary["the"]
    assert index.df[column] > index.corpus_size / 2
    assert index.idf[column] == pytest.approx(0.25 * index.average_idf)


@pytest.mark.parametrize("query", ["", "   ", "?!.,", "zzzz qqqq"])
def test_queries_with_no_usable_terms_return_nothing(random_corpus, query):
    assert BM25Retriever(random_corpus).retrieve(query, 10) == []


def test_long_numeric_and_abbreviation_queries(random_corpus):
    bm25 = BM25Retriever(random_corpus, preprocessing=PreprocessingConfig(remove_stopwords=True, stemming=True))
    long_query = " ".join(["mortgage"] * 500 + ["401k"])
    hits = bm25.retrieve(long_query, 10)
    assert hits and all(np.isfinite(s) for _, s in hits)
    assert bm25.retrieve("401k", 5) and bm25.retrieve("IRA Roth", 5)


@pytest.mark.parametrize("bad", [dict(k1=0), dict(k1=-1), dict(b=1.5), dict(b=-0.1), dict(epsilon=-1),
                                 dict(k1=float("nan")), dict(b=True), dict(engine="lucene")])
def test_invalid_configuration_is_rejected(random_corpus, bad):
    with pytest.raises(ValueError):
        BM25Retriever(random_corpus, **bad)


def test_pre_tokenized_documents_must_match_the_corpus(random_corpus):
    with pytest.raises(ValueError):
        BM25Retriever(random_corpus, tokens=[["a"]])
