import pytest
from src.base_models import TfidfRetriever
from src.ui.search_service import SearchService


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
