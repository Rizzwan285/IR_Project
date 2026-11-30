"""Batched pretrained encoding with a content-addressed cache and exact cosine search."""
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from config import DEFAULTS
from .base import BaseRetriever
from .utils import corpus_ids, corpus_fingerprint, document_text, top_k, validate_query, validate_k

log = logging.getLogger(__name__)


def normalize(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError("Encoder must return a finite two-dimensional embedding matrix")
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


class DenseRetriever(BaseRetriever):
    def __init__(self, corpus, model_name=DEFAULTS.dense_model, revision=None,
                 batch_size=DEFAULTS.batch_size, device=None, cache_dir=None,
                 encoder=None, cache_identity=None):
        validate_k(batch_size)
        self.doc_ids = corpus_ids(corpus)
        self.model_name, self.batch_size = model_name, batch_size
        if revision is None and model_name == DEFAULTS.dense_model:
            revision = DEFAULTS.dense_revision
        self.cache_hit = False
        injected = encoder is not None
        if injected and cache_dir and not cache_identity:
            raise ValueError("Injected encoder disk caching requires an explicit cache_identity")
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(model_name, revision=revision, device=device)
        self.encoder = encoder
        self.device = str(getattr(encoder, "device", "injected"))
        resolved = None
        if not injected:
            resolved = getattr(encoder[0].auto_model.config, "_commit_hash", None)
        self.resolved_revision = resolved or revision or cache_identity
        identity = {
            "schema": 1, "corpus_sha256": corpus_fingerprint(corpus),
            "model": model_name, "revision": self.resolved_revision,
            "encoder_identity": cache_identity, "normalization": "l2-float32",
            "max_seq_length": getattr(encoder, "max_seq_length", None),
            "sentence_transformers": importlib.metadata.version("sentence-transformers"),
            "text": "title-space-text-v1", "device": self.device,
        }
        self.cache_metadata = identity
        cache_path = None
        if cache_dir and self.resolved_revision:
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            cache_path = Path(cache_dir) / f"{key}.npz"
            if cache_path.exists():
                try:
                    with np.load(cache_path, allow_pickle=False) as saved:
                        values = saved["embeddings"]
                        if json.loads(str(saved["metadata"])) != identity:
                            raise ValueError("cache metadata mismatch")
                        if values.ndim != 2 or values.shape[0] != len(self.doc_ids) or not np.isfinite(values).all():
                            raise ValueError("invalid cached embeddings")
                        norms = np.linalg.norm(values, axis=1)
                        if not np.all(np.isclose(norms, 1, atol=1e-4) | (norms == 0)):
                            raise ValueError("cached embeddings are not normalized")
                        self.embeddings = values.astype(np.float32, copy=False)
                        self.cache_hit = True
                        log.info("Reusing embeddings: %s", cache_path)
                        return
                except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
                    log.warning("Rebuilding invalid embedding cache: %s", exc)
        if not self.doc_ids:
            self.embeddings = np.empty((0, 0), dtype=np.float32)
            return
        from tqdm import tqdm
        self.embeddings = None
        for start in tqdm(range(0, len(self.doc_ids), batch_size), desc="Encoding corpus"):
            ids = self.doc_ids[start:start + batch_size]
            batch = normalize(encoder.encode([document_text(corpus[d]) for d in ids],
                                             batch_size=batch_size, convert_to_numpy=True,
                                             show_progress_bar=False))
            if batch.shape[0] != len(ids):
                raise ValueError("Encoder returned incorrect batch length")
            if self.embeddings is None:
                self.embeddings = np.empty((len(self.doc_ids), batch.shape[1]), dtype=np.float32)
            self.embeddings[start:start + len(ids)] = batch
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Atomic replacement: a failed/interrupted write cannot become a valid cache.
            with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npz", delete=False) as f:
                temporary = Path(f.name)
            try:
                np.savez(temporary, embeddings=self.embeddings, metadata=json.dumps(identity, sort_keys=True))
                os.replace(temporary, cache_path)
            finally:
                temporary.unlink(missing_ok=True)

    def retrieve(self, query, k=10):
        if not validate_query(query, k) or not self.doc_ids:
            return []
        vector = normalize(self.encoder.encode([query], convert_to_numpy=True, show_progress_bar=False))
        if vector.shape != (1, self.embeddings.shape[1]):
            raise ValueError("Query embedding shape does not match corpus embeddings")
        # One score per document; no Q x N similarity matrix or approximate index.
        scores = self.embeddings @ vector[0]
        return top_k(self.doc_ids, scores, k)
