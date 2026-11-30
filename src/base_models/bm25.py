import math
from rank_bm25 import BM25Okapi
from config import DEFAULTS
from src.preprocessing import TextPreprocessor
from .base import BaseRetriever
from .utils import corpus_ids, document_text, top_k, validate_query


class BM25Retriever(BaseRetriever):
    def __init__(self, corpus, k1=DEFAULTS.bm25_k1, b=DEFAULTS.bm25_b,
                 epsilon=DEFAULTS.bm25_epsilon, preprocessing=None):
        if not all(math.isfinite(v) for v in (k1, b, epsilon)) or k1 <= 0 or not 0 <= b <= 1 or epsilon < 0:
            raise ValueError("Require finite k1 > 0, 0 <= b <= 1, epsilon >= 0")
        self.doc_ids = corpus_ids(corpus)
        self.preprocessor = TextPreprocessor(preprocessing)
        tokens = [self.preprocessor(document_text(corpus[d])) for d in self.doc_ids]
        self.index = BM25Okapi(tokens, k1=k1, b=b, epsilon=epsilon) if any(tokens) else None

    def retrieve(self, query, k=10):
        if not validate_query(query, k) or self.index is None:
            return []
        tokens = self.preprocessor(query)
        if not any(t in self.index.idf for t in tokens):
            return []
        return top_k(self.doc_ids, self.index.get_scores(tokens), k)
