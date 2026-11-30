"""UI-independent search decoration. No relevance labels enter this layer."""
from dataclasses import dataclass
import time
from src.base_models.utils import validate_query


@dataclass
class SearchResult:
    rank: int
    document_id: str
    title: str
    passage: str
    score: float


@dataclass
class SearchResponse:
    model: str
    results: list[SearchResult]
    latency_ms: float


class SearchService:
    def __init__(self, corpus, retriever, model):
        self.corpus, self.retriever, self.model = corpus, retriever, model

    def search(self, query, k=10):
        validate_query(query, k)
        start = time.perf_counter()
        hits = self.retriever.retrieve(query, k)
        latency = (time.perf_counter() - start) * 1000
        results = [SearchResult(rank, did, self.corpus[did].get("title") or "",
                                self.corpus[did]["text"], score)
                   for rank, (did, score) in enumerate(hits, 1)]
        return SearchResponse(self.model, results, latency)
