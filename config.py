"""Single source of defaults; CLI overrides are serialized with each run.

Every tuned value below was chosen on the DEV split only (outputs/presentation/*.json) and frozen
before the follow-up test evaluation. ORIGINAL_SETTINGS records the values of the first project
run (outputs/baseline_eval.json) so both can be reported side by side.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
# Final presentation-branch results. outputs/baseline_eval.json keeps the original run unchanged.
PRESENTATION_DIR = OUTPUT_DIR / "presentation"


@dataclass(frozen=True)
class PreprocessingConfig:
    lowercase: bool = True
    token_pattern: str = r"\b\w+\b"
    remove_stopwords: bool = False
    stemming: bool = False
    lemmatization: bool = False


# Dev ablation (outputs/presentation/preprocessing_ablation_dev_*.json): scikit-learn stopwords plus
# Porter stemming gave the best BM25 dev nDCG@10 at both the original and the tuned k1/b.
LEXICAL_PREPROCESSING = PreprocessingConfig(remove_stopwords=True, stemming=True)


@dataclass(frozen=True)
class Settings:
    # Lexical models only (TF-IDF, BM25 and the BM25 half of each hybrid). Dense sees raw text.
    preprocessing: PreprocessingConfig = field(default_factory=lambda: LEXICAL_PREPROCESSING)
    k_values: tuple[int, ...] = (1, 3, 5, 10, 20, 100)
    bm25_k1: float = 1.0           # dev grid k1 x b, 30 points (original: rank_bm25 default 1.5)
    bm25_b: float = 0.5            # dev grid (original: rank_bm25 default 0.75)
    bm25_epsilon: float = 0.25     # rank_bm25 default IDF floor, not tuned
    dense_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Immutable checkpoint for reproducibility, override for another model.
    dense_revision: str | None = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    batch_size: int = 64           # engineering choice for CPU encoding; does not change embeddings
    # CPU by default: the shipped embedding cache is keyed by device, so auto-selecting MPS (Mac) or CUDA
    # would silently re-encode the corpus. Override with FINSEARCH_DEVICE=cuda|mps, or "auto".
    device: str | None = None if os.environ.get("FINSEARCH_DEVICE") == "auto" else os.environ.get("FINSEARCH_DEVICE", "cpu")
    cache_dir: str = str(ROOT / ".cache" / "embeddings")
    # Hybrid fusion of BM25 + Dense, chosen on dev (outputs/presentation/fusion_tuning_dev.json).
    fusion_candidate_k: int = 200  # candidates from each component (searched 20, 50, 100, 200; original 100)
    rrf_k: int = 5                 # RRF constant (searched 1..200; same value as the original selection)
    hybrid_alpha: float = 0.4      # BM25 weight in weighted fusion (searched 0..1 step 0.05; original 0.3)


DEFAULTS = Settings()
ORIGINAL_SETTINGS = Settings(preprocessing=PreprocessingConfig(), bm25_k1=1.5, bm25_b=0.75,
                             fusion_candidate_k=100, rrf_k=5, hybrid_alpha=0.3)
