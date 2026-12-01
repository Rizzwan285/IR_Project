"""Pre-presentation check: is everything the live demo needs present and still behaving as verified?

    python scripts/check_demo.py            # about a minute; no internet needed once set up

Checks the dataset, the saved results the Presentation page reads, the dense embedding cache, that MiniLM
loads offline, and that each verified demo question still puts its first judged relevant passage at the
expected rank for BM25, Dense and Hybrid Weighted. Prints OK / FAIL per line; exit code 1 on any failure.
"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # prove the demo does not need the internet
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from config import DATA_DIR, DEFAULTS, PRESENTATION_DIR  # noqa: E402

FILES = ("baseline_eval.json", "analysis_test.json", "illustrations.json", "bm25_grid_dev.json",
         "fusion_tuning_dev.json", "latency_test.json", "preprocessing_ablation_dev_k1_1.5_b_0.75.json")
failures = 0


def report(ok, text):
    global failures
    failures += not ok
    print(f"[{'OK' if ok else 'FAIL'}] {text}")


def main():
    report((DATA_DIR / "fiqa" / "corpus.jsonl").exists(), f"FiQA dataset in {DATA_DIR / 'fiqa'}")
    for name in FILES:
        report((PRESENTATION_DIR / name).exists(), f"saved result outputs/presentation/{name}")
    caches = list(Path(DEFAULTS.cache_dir).glob("*.npz"))
    report(bool(caches), f"dense embedding cache in {DEFAULTS.cache_dir}")
    analysis_path = PRESENTATION_DIR / "analysis_test.json"
    if failures or not analysis_path.exists():
        print("Fix the missing files first (see docs/NEW_MACHINE_SETUP.md or scripts/artifacts.py unpack).")
        return 1
    from src.runtime import configure_threads
    configure_threads()
    from src.data_loader import load_corpus
    from src.evaluation.baselines import build_hybrid, build_retriever
    corpus = load_corpus(DATA_DIR, download=False)
    bm25 = build_retriever("bm25", corpus, DEFAULTS)
    try:
        dense = build_retriever("dense", corpus, DEFAULTS)
        report(dense.cache_hit, "MiniLM loaded offline and reused the embedding cache (no 40-minute re-encode)")
    except Exception as exc:  # the demo can still fall back to the Query explorer
        report(False, f"MiniLM could not load: {type(exc).__name__}: {exc}")
        return 1
    models = {"bm25": bm25, "dense": dense, "hybrid_weighted": build_hybrid("hybrid_weighted", bm25, dense, DEFAULTS)}
    demo = json.loads(analysis_path.read_text(encoding="utf-8"))["demo_queries"]
    for purpose, row in demo.items():
        if not row:
            continue
        relevant = set(row["relevant_ids"])
        for name, retriever in models.items():
            hits = retriever.retrieve(row["text"], 100)
            rank = next((i for i, (doc, _) in enumerate(hits, 1) if doc in relevant), None)
            expected = row["first_relevant"][name]
            report(rank == expected, f"{purpose:9} {name:16} first relevant rank {rank} (expected {expected}): "
                                     f"{row['text']}")
    print("All checks passed. Start the app with ./run_app.sh" if not failures else f"{failures} check(s) failed.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
