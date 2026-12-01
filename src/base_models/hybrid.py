"""Hybrid retrieval: fuse an independent lexical (BM25) and semantic (dense) ranking.

Both component retrievers are built from the corpus only; no relevance judgment ever
enters this module. The pure functions below are shared by the live retriever and the
offline tuner (src/evaluation/tune_fusion.py), so the settings chosen on the dev split
are exactly the ones evaluated on test.

Candidate generation: each component proposes its top ``candidate_k`` documents. Lexical
candidates with a non-positive score share no weighted query term with the question, so
they are not candidates at all (their order would be an arbitrary ID tie-break).
"""
from .base import BaseRetriever
from .utils import validate_k, validate_query

FUSION_METHODS = ("rrf", "weighted")


def ordered(scores):
    """Dict of doc -> score as the shared contract: descending score, then ascending ID."""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def min_max(hits):
    """Per-query min-max normalisation of one candidate list into [0, 1].

    Raw BM25 (unbounded) and cosine (-1..1) scores live on different scales, so they
    cannot be added directly. A list whose scores are all equal maps to 1.0.
    """
    if not hits:
        return {}
    values = [score for _, score in hits]
    low, high = min(values), max(values)
    if high == low:
        return {doc: 1.0 for doc, _ in hits}
    return {doc: (score - low) / (high - low) for doc, score in hits}


def rrf_scores(rankings, rrf_k=60):
    """Reciprocal rank fusion (Cormack et al., 2009): sum of 1 / (rrf_k + rank)."""
    validate_k(rrf_k)
    fused = {}
    for hits in rankings:
        for rank, (doc, _) in enumerate(hits, 1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (rrf_k + rank)
    return fused


def weighted_scores(rankings, weights):
    """Convex combination of min-max normalised scores; a missing document contributes 0."""
    fused = {}
    for hits, weight in zip(rankings, weights, strict=True):
        for doc, value in min_max(hits).items():
            fused[doc] = fused.get(doc, 0.0) + weight * value
    return fused


def lexical_candidates(hits):
    return [(doc, score) for doc, score in hits if score > 0]


def fuse(method, lexical_hits, semantic_hits, *, alpha=0.3, rrf_k=60):
    """Fuse two ranked candidate lists. ``alpha`` is the lexical weight for weighted fusion."""
    if method not in FUSION_METHODS:
        raise ValueError(f"Unknown fusion method {method!r}; expected one of {FUSION_METHODS}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    lexical = lexical_candidates(lexical_hits)
    if method == "rrf":
        return ordered(rrf_scores((lexical, semantic_hits), rrf_k))
    return ordered(weighted_scores((lexical, semantic_hits), (alpha, 1.0 - alpha)))


class HybridRetriever(BaseRetriever):
    """Late fusion of two already-built retrievers; it holds no copy of the corpus."""

    def __init__(self, lexical, semantic, method="rrf", *, alpha=0.3, rrf_k=60, candidate_k=100):
        if method not in FUSION_METHODS:
            raise ValueError(f"Unknown fusion method {method!r}")
        validate_k(candidate_k)
        validate_k(rrf_k)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must lie in [0, 1]")
        self.lexical, self.semantic = lexical, semantic
        self.method, self.alpha, self.rrf_k, self.candidate_k = method, alpha, rrf_k, candidate_k

    def candidates(self, query, k=10):
        depth = max(self.candidate_k, k)
        return self.lexical.retrieve(query, depth), self.semantic.retrieve(query, depth)

    def _fuse(self, lexical_hits, semantic_hits):
        return fuse(self.method, lexical_hits, semantic_hits, alpha=self.alpha, rrf_k=self.rrf_k)

    def retrieve(self, query, k=10):
        if not validate_query(query, k):
            return []
        return self._fuse(*self.candidates(query, k))[:k]

    def explain(self, query, k=10):
        """Fused hits plus each component's rank, raw score and contribution, for the UI."""
        if not validate_query(query, k):
            return []
        lexical_hits, semantic_hits = self.candidates(query, k)
        lexical = lexical_candidates(lexical_hits)
        lex_rank = {doc: (rank, score) for rank, (doc, score) in enumerate(lexical, 1)}
        sem_rank = {doc: (rank, score) for rank, (doc, score) in enumerate(semantic_hits, 1)}
        lex_norm, sem_norm = min_max(lexical), min_max(semantic_hits)

        def bounds(hits):
            values = [score for _, score in hits]
            return (min(values), max(values)) if values else (None, None)

        lex_bounds, sem_bounds = bounds(lexical), bounds(semantic_hits)
        rows = []
        for doc, fused in self._fuse(lexical_hits, semantic_hits)[:k]:
            lr, ls = lex_rank.get(doc, (None, None))
            sr, ss = sem_rank.get(doc, (None, None))
            if self.method == "rrf":
                lc = 1.0 / (self.rrf_k + lr) if lr else 0.0
                sc = 1.0 / (self.rrf_k + sr) if sr else 0.0
            else:
                lc = self.alpha * lex_norm.get(doc, 0.0)
                sc = (1.0 - self.alpha) * sem_norm.get(doc, 0.0)
            rows.append({"document_id": doc, "score": fused, "method": self.method,
                         "alpha": self.alpha, "rrf_k": self.rrf_k, "candidate_depth": max(self.candidate_k, k),
                         "lexical_rank": lr, "lexical_score": ls, "lexical_contribution": lc,
                         "lexical_normalized": lex_norm.get(doc) if lr else None,
                         "lexical_min": lex_bounds[0], "lexical_max": lex_bounds[1],
                         "lexical_candidates": len(lexical),
                         "semantic_rank": sr, "semantic_score": ss, "semantic_contribution": sc,
                         "semantic_normalized": sem_norm.get(doc) if sr else None,
                         "semantic_min": sem_bounds[0], "semantic_max": sem_bounds[1],
                         "semantic_candidates": len(semantic_hits)})
        return rows
