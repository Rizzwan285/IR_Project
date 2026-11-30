import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.preprocessing import TextPreprocessor
from .base import BaseRetriever
from .utils import corpus_ids, document_text, top_k, validate_query


class TfidfRetriever(BaseRetriever):
    def __init__(self, corpus, preprocessing=None):
        self.doc_ids = corpus_ids(corpus)
        self.preprocessor = TextPreprocessor(preprocessing)
        self.vectorizer = TfidfVectorizer(analyzer=self.preprocessor, norm="l2", dtype=np.float32)
        self.doc_matrix = None
        if self.doc_ids:
            try:
                self.doc_matrix = self.vectorizer.fit_transform(document_text(corpus[d]) for d in self.doc_ids)
            except ValueError as exc:
                if "empty vocabulary" not in str(exc):
                    raise

    def retrieve(self, query, k=10):
        if not validate_query(query, k) or self.doc_matrix is None:
            return []
        vector = self.vectorizer.transform([query])
        if vector.nnz == 0:
            return []
        # Only one N x 1 score vector becomes dense, never the document-term matrix.
        scores = (self.doc_matrix @ vector.T).toarray().ravel()
        return top_k(self.doc_ids, scores, k)
