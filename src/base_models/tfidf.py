import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from src.preprocessing import TextPreprocessor
from .base import BaseRetriever
from .utils import corpus_ids, document_text, top_k, validate_query


class TfidfRetriever(BaseRetriever):
    """Vector space model: raw term frequency x smoothed IDF, L2-normalized, ranked by cosine.

    scikit-learn defaults: idf(t) = ln((1 + N) / (1 + df(t))) + 1 (smooth_idf=True), raw counts
    (sublinear_tf=False), unit-length rows (norm="l2"). Cosine is then a plain dot product.
    """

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

    def explain_document(self, query, document_id):
        """Per query term: IDF, both normalized weights and their product (the products sum to the cosine)."""
        if self.doc_matrix is None:
            return None
        position = int(np.searchsorted(self.doc_ids, document_id))
        if position >= len(self.doc_ids) or self.doc_ids[position] != document_id:
            raise KeyError(document_id)
        vocabulary, idf = self.vectorizer.vocabulary_, self.vectorizer.idf_
        terms = self.preprocessor(query)
        query_vector = self.vectorizer.transform([query])
        q_weight = dict(zip(query_vector.indices.tolist(), query_vector.data.tolist()))
        row = self.doc_matrix[position]
        d_weight = dict(zip(row.indices.tolist(), row.data.tolist()))
        rows = []
        for term in dict.fromkeys(terms):
            column = vocabulary.get(term)
            qw = q_weight.get(column, 0.0) if column is not None else 0.0
            dw = d_weight.get(column, 0.0) if column is not None else 0.0
            rows.append({"term": term, "query_count": terms.count(term),
                         "idf": float(idf[column]) if column is not None else None,
                         "query_weight": qw, "doc_weight": dw, "contribution": qw * dw})
        return {"terms": rows, "score": float(sum(r["contribution"] for r in rows))}
