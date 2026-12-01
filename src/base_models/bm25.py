"""Okapi BM25 with the exact formula and IDF floor of ``rank_bm25.BM25Okapi``.

The original project called ``rank_bm25`` directly. That library loops over every document in
pure Python for every query term (about 0.2 s per FiQA query). The default ``engine="inverted"``
computes the same numbers from a sparse inverted index: for each query term it visits only the
documents that contain it (its postings) and adds exactly the value ``rank_bm25`` would add. A
document that lacks the term would receive ``idf * 0 / (0 + norm) = 0`` from ``rank_bm25``, so
skipping it changes nothing. Operations are applied in the same order and in float64, so scores
are bit-identical (checked in tests/test_bm25_engine.py and, on every dev and test query, by
``python -m src.evaluation.presentation_experiments equivalence``).

The single intended difference: with ``b = 1`` an empty passage has ``norm = 0`` and
``rank_bm25`` evaluates ``0 / 0 = NaN``. The inverted engine gives it 0, the limit of the
formula. FiQA contains 38 empty passages, so ``rank_bm25`` cannot run at ``b = 1`` here.

``engine="rank_bm25"`` keeps the original library path for comparison and latency benchmarks.
"""
from array import array
import math
import numpy as np
from scipy import sparse
from config import DEFAULTS
from src.preprocessing import TextPreprocessor
from .base import BaseRetriever
from .utils import corpus_ids, document_text, top_k, validate_query

ENGINES = ("inverted", "rank_bm25")


def validate_parameters(k1, b, epsilon):
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (k1, b, epsilon))
    if not numbers or k1 <= 0 or not 0 <= b <= 1 or epsilon < 0:
        raise ValueError("Require finite k1 > 0, 0 <= b <= 1, epsilon >= 0")


class InvertedBM25:
    """Postings, document frequencies, IDF and the k1/b length normaliser."""

    def __init__(self, token_lists, k1=DEFAULTS.bm25_k1, b=DEFAULTS.bm25_b, epsilon=DEFAULTS.bm25_epsilon):
        validate_parameters(k1, b, epsilon)
        self.corpus_size = len(token_lists)
        if not self.corpus_size or not any(token_lists):
            raise ValueError("BM25 needs at least one nonempty document")
        # Vocabulary in first-occurrence order, as rank_bm25 builds its document-frequency dict,
        # so the average IDF (and therefore the epsilon floor) is summed in the same order.
        self.vocabulary, df = {}, array("q")
        rows, cols, counts = array("q"), array("q"), array("q")
        doc_len = np.empty(self.corpus_size, dtype=np.int64)
        for i, tokens in enumerate(token_lists):
            doc_len[i] = len(tokens)
            frequencies = {}
            for token in tokens:
                frequencies[token] = frequencies.get(token, 0) + 1
            for token, count in frequencies.items():
                column = self.vocabulary.get(token)
                if column is None:
                    column = self.vocabulary[token] = len(self.vocabulary)
                    df.append(0)
                df[column] += 1
                rows.append(i)
                cols.append(column)
                counts.append(count)
        self.doc_len = doc_len
        self.avgdl = int(doc_len.sum()) / self.corpus_size
        self.df = np.frombuffer(df, dtype=np.int64).copy()
        postings = sparse.csc_matrix((np.frombuffer(counts, dtype=np.int64),
                                      (np.frombuffer(rows, dtype=np.int64), np.frombuffer(cols, dtype=np.int64))),
                                     shape=(self.corpus_size, len(self.vocabulary)), dtype=np.int64)
        postings.sort_indices()
        self.indptr, self.indices, self.tf = postings.indptr, postings.indices, postings.data
        self.epsilon = epsilon
        self.idf = self._idf(epsilon)
        self.set_parameters(k1, b)

    def _idf(self, epsilon):
        values, total, negative = np.empty(len(self.df)), 0.0, []
        for column, freq in enumerate(self.df.tolist()):
            value = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
            values[column] = value
            total += value
            if value < 0:
                negative.append(column)
        self.average_idf = total / len(values)
        values[negative] = epsilon * self.average_idf
        return values

    def set_parameters(self, k1, b):
        """Change k1 and b without rebuilding the postings (used by the dev grid search)."""
        validate_parameters(k1, b, self.epsilon)
        self.k1, self.b = k1, b
        # Same expression and evaluation order as rank_bm25.get_scores.
        self.norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)

    def nbytes(self):
        return sum(a.nbytes for a in (self.indptr, self.indices, self.tf, self.df, self.idf, self.doc_len, self.norm))

    def postings(self, term):
        column = self.vocabulary.get(term)
        if column is None:
            return None, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        lo, hi = self.indptr[column], self.indptr[column + 1]
        return column, self.indices[lo:hi], self.tf[lo:hi]

    def get_scores(self, tokens):
        score = np.zeros(self.corpus_size)
        for token in tokens:  # a repeated query term is added again, exactly as in rank_bm25
            column, docs, tf = self.postings(token)
            if column is None or self.idf[column] == 0:
                continue
            score[docs] += self.idf[column] * (tf * (self.k1 + 1) / (tf + self.norm[docs]))
        return score

    def term_contributions(self, tokens, doc_index):
        """Per distinct query term: query count, tf in the document, df, IDF and summed contribution."""
        rows = {}
        for token in tokens:
            if token in rows:
                rows[token]["query_count"] += 1
                rows[token]["contribution"] += rows[token]["single"]
                continue
            column, docs, tf = self.postings(token)
            row = {"term": token, "query_count": 1, "tf": 0, "df": 0, "idf": None, "single": 0.0, "contribution": 0.0}
            if column is not None:
                position = np.searchsorted(docs, doc_index)
                count = int(tf[position]) if position < len(docs) and docs[position] == doc_index else 0
                idf = float(self.idf[column])
                single = idf * (count * (self.k1 + 1) / (count + self.norm[doc_index])) if count else 0.0
                row.update(tf=count, df=int(self.df[column]), idf=idf, single=float(single), contribution=float(single))
            rows[token] = row
        for row in rows.values():
            row.pop("single")
        return list(rows.values())


class BM25Retriever(BaseRetriever):
    def __init__(self, corpus, k1=DEFAULTS.bm25_k1, b=DEFAULTS.bm25_b,
                 epsilon=DEFAULTS.bm25_epsilon, preprocessing=None, engine="inverted", tokens=None):
        validate_parameters(k1, b, epsilon)
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {ENGINES}")
        self.engine, self.k1, self.b, self.epsilon = engine, k1, b, epsilon
        self.doc_ids = corpus_ids(corpus)
        self.preprocessor = TextPreprocessor(preprocessing)
        if tokens is None:
            tokens = [self.preprocessor(document_text(corpus[d])) for d in self.doc_ids]
        elif len(tokens) != len(self.doc_ids):
            raise ValueError("Pre-tokenized documents must match the sorted corpus IDs")
        self.index = None
        if any(tokens):
            if engine == "inverted":
                self.index = InvertedBM25(tokens, k1, b, epsilon)
            else:
                from rank_bm25 import BM25Okapi
                self.index = BM25Okapi(tokens, k1=k1, b=b, epsilon=epsilon)
                self.index.vocabulary = self.index.idf

    def scores(self, query):
        """Full score vector aligned with ``doc_ids``; None when no query term is in the vocabulary."""
        tokens = self.preprocessor(query)
        if self.index is None or not any(t in self.index.vocabulary for t in tokens):
            return None
        return self.index.get_scores(tokens)

    def retrieve(self, query, k=10):
        if not validate_query(query, k):
            return []
        values = self.scores(query)
        return [] if values is None else top_k(self.doc_ids, values, k)

    def explain_document(self, query, document_id):
        """Term-level breakdown of one document's score (inverted engine only)."""
        if self.engine != "inverted" or self.index is None:
            return None
        position = int(np.searchsorted(self.doc_ids, document_id))
        if position >= len(self.doc_ids) or self.doc_ids[position] != document_id:
            raise KeyError(document_id)
        terms = self.index.term_contributions(self.preprocessor(query), position)
        return {"terms": terms, "doc_length": int(self.index.doc_len[position]), "avgdl": self.index.avgdl,
                "k1": self.k1, "b": self.b, "score": sum(t["contribution"] for t in terms)}
