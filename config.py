"""Single source of defaults; CLI overrides are serialized with each run."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"


@dataclass(frozen=True)
class PreprocessingConfig:
    lowercase: bool = True
    token_pattern: str = r"\b\w+\b"
    remove_stopwords: bool = False
    stemming: bool = False
    lemmatization: bool = False


@dataclass(frozen=True)
class Settings:
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    k_values: tuple[int, ...] = (1, 3, 5, 10, 20, 100)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_epsilon: float = 0.25
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Immutable checkpoint for reproducibility, override for another model.
    dense_revision: str | None = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    batch_size: int = 64
    # CPU by default: the shipped embedding cache is keyed by device, so auto-selecting MPS (Mac) or CUDA
    # would silently re-encode the corpus. Override with FINSEARCH_DEVICE=cuda|mps, or "auto".
    device: str | None = None if os.environ.get("FINSEARCH_DEVICE") == "auto" else os.environ.get("FINSEARCH_DEVICE", "cpu")
    cache_dir: str = str(ROOT / ".cache" / "embeddings")
    # Hybrid fusion of BM25 + dense. Chosen on the DEV split only (src/evaluation/tune_fusion.py,
    # outputs/fusion_tuning_dev.json) and then frozen before the test evaluation.
    fusion_candidate_k: int = 100  # candidates proposed by each component per query
    rrf_k: int = 5                 # reciprocal-rank-fusion constant (best of 1..200 on dev; canonical 60 was worse)
    hybrid_alpha: float = 0.3      # lexical (BM25) weight in weighted fusion (best of 0..1 step 0.05 on dev)


DEFAULTS = Settings()
