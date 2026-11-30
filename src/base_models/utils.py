import hashlib
import json
from numbers import Integral
import numpy as np


def validate_k(k):
    if isinstance(k, bool) or not isinstance(k, Integral) or k <= 0:
        raise ValueError("k must be a positive integer")


def validate_query(query, k):
    validate_k(k)
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    return bool(query.strip())


def document_text(doc):
    return " ".join(value for value in (doc.get("title") or "", doc["text"]) if value).strip()


def corpus_ids(corpus):
    if any(not isinstance(d, str) or not d for d in corpus):
        raise ValueError("Document IDs must be nonempty strings")
    return sorted(corpus)


def corpus_fingerprint(corpus):
    digest = hashlib.sha256()
    for doc_id in corpus_ids(corpus):
        digest.update(json.dumps([doc_id, document_text(corpus[doc_id])], ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def top_k(doc_ids, scores, k):
    validate_k(k)
    values = np.asarray(scores).reshape(-1)
    if len(values) != len(doc_ids) or not np.isfinite(values).all():
        raise ValueError("Scores must be finite and match document IDs")
    # All callers store IDs in sorted order; stable sorting defines ties.
    order = np.argsort(-values, kind="stable")[:k]
    return [(doc_ids[i], float(values[i])) for i in order]
