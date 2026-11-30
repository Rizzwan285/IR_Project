"""UI-independent search decoration. No relevance labels enter this layer."""
from dataclasses import dataclass, field
import html
import re
import time
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from src.base_models.utils import validate_query

WORD = re.compile(r"\b\w+\b")


@dataclass
class SearchResult:
    rank: int
    document_id: str
    title: str
    passage: str
    score: float
    breakdown: dict = field(default_factory=dict)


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
        explain = getattr(self.retriever, "explain", None)
        rows = explain(query, k) if explain else None
        hits = [(row["document_id"], row["score"]) for row in rows] if rows is not None else \
            self.retriever.retrieve(query, k)
        latency = (time.perf_counter() - start) * 1000
        details = {row["document_id"]: row for row in rows} if rows is not None else {}
        results = [SearchResult(rank, did, self.corpus[did].get("title") or "", self.corpus[did]["text"], score,
                                details.get(did, {}))
                   for rank, (did, score) in enumerate(hits, 1)]
        return SearchResponse(self.model, results, latency)


def query_terms(query):
    """Content words of the query (lowercased, stopwords removed) — used only for highlighting."""
    return {t for t in WORD.findall(query.lower()) if t not in ENGLISH_STOP_WORDS and len(t) > 1}


def highlight(text, terms, limit=None):
    """HTML-escaped passage with exact query-word matches wrapped in <mark>.

    Highlighting shows *lexical* overlap only, which makes it easy to see when a dense or
    hybrid model retrieved a passage that shares few or no words with the question.
    """
    text = html.unescape(text)  # FiQA stores some characters as entities (&gt;, &amp;); show them as text
    clipped = text if limit is None or len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"
    out, last = [], 0
    for match in WORD.finditer(clipped):
        if match.group(0).lower() in terms:
            out.append(html.escape(clipped[last:match.start()]))
            out.append(f"<mark>{html.escape(match.group(0))}</mark>")
            last = match.end()
    out.append(html.escape(clipped[last:]))
    return "".join(out).replace("$", "&#36;").replace("\n", "<br>")


def term_overlap(text, terms):
    """Fraction of distinct query content words that appear in the passage."""
    if not terms:
        return 0.0
    words = {w.lower() for w in WORD.findall(text)}
    return len(terms & words) / len(terms)


def agreement(responses):
    """Rank of every retrieved passage in every model's list (None = not retrieved)."""
    ranks = {}
    for response in responses:
        for hit in response.results:
            ranks.setdefault(hit.document_id, {})[response.model] = hit.rank
    models = [r.model for r in responses]
    rows = [{"document_id": doc, **{m: found.get(m) for m in models}, "found_by": len(found)}
            for doc, found in ranks.items()]
    rows.sort(key=lambda r: (-r["found_by"], min(v for v in (r[m] for m in models) if v), r["document_id"]))
    return rows
