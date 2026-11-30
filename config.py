"""Single source of defaults; CLI overrides are serialized with each run."""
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
    device: str | None = None  # SentenceTransformer auto-selects CUDA/MPS/CPU.
    cache_dir: str = str(ROOT / ".cache" / "embeddings")


DEFAULTS = Settings()
