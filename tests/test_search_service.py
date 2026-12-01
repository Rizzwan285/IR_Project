import pytest
from src.base_models import TfidfRetriever
from src.base_models import BM25Retriever, DenseRetriever
from src.evaluation.baselines import build_hybrid
from src.ui.search_service import SearchService, agreement, highlight, query_terms, term_overlap


def test_service(corpus):
    model = TfidfRetriever(corpus)
    service = SearchService(corpus, model, "tfidf")
    response = service.search("bonds", 2)
    assert response.results[0].document_id == "01"
    assert response.results[0].title == "Bonds"
    assert response.results[0].rank == 1
    assert response.latency_ms >= 0
    assert service.search(" ").results == []
    assert service.retriever is model
    with pytest.raises(ValueError):
        service.search("bonds", 0)


def test_hybrid_results_carry_a_score_breakdown(corpus, encoder):
    hybrid = build_hybrid("hybrid_weighted", BM25Retriever(corpus), DenseRetriever(corpus, encoder=encoder))
    response = SearchService(corpus, hybrid, "hybrid_weighted").search("bonds", 3)
    first = response.results[0]
    assert first.document_id == "01"
    assert first.breakdown["lexical_rank"] == 1
    assert first.breakdown["lexical_contribution"] + first.breakdown["semantic_contribution"] == pytest.approx(first.score)


def test_highlight_escapes_html_and_marks_only_content_words():
    terms = query_terms("What is the <b>tax</b> on $500 bonds?")
    assert "the" not in terms and {"tax", "bonds", "500"} <= terms
    marked = highlight("Bonds & <script>x</script> pay tax of $5\nnext", terms)
    assert "<script>" not in marked and "&lt;script&gt;" in marked
    assert "<mark>Bonds</mark>" in marked and "<mark>tax</mark>" in marked
    assert "$" not in marked and "<br>" in marked
    assert highlight("one two three four", set(), limit=9).endswith("...")
    assert term_overlap("bonds pay interest", {"bonds", "stocks"}) == 0.5


def test_highlight_follows_the_lexical_preprocessing():
    """With stemming, a highlighted word is exactly a word that the lexical models matched."""
    from config import PreprocessingConfig
    from src.preprocessing import TextPreprocessor
    pre = TextPreprocessor(PreprocessingConfig(remove_stopwords=True, stemming=True))
    terms = query_terms("Investing in the funds", pre)
    assert terms == {"invest", "fund"}
    marked = highlight("An investment fund for the investor", terms, preprocessor=pre)
    assert "<mark>investment</mark>" in marked and "<mark>fund</mark>" in marked and "<mark>the</mark>" not in marked
    assert term_overlap("investing fund it", terms, pre) == 1.0
    assert term_overlap("investors fund it", terms, pre) == 0.5  # Porter: investors -> investor


def test_agreement_orders_consensus_first(corpus):
    service = SearchService(corpus, TfidfRetriever(corpus), "tfidf")
    a, b = service.search("bonds stocks", 2), service.search("bonds", 1)
    b.model = "other"
    rows = agreement([a, b])
    assert rows[0]["document_id"] == "01" and rows[0]["found_by"] == 2
