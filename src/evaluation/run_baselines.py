"""Run FiQA baselines and BM25+dense hybrids with a shared evaluated query population."""
import argparse
from dataclasses import replace
import logging
from config import DEFAULTS, DATA_DIR, OUTPUT_DIR
from src.data_loader import load_fiqa
from .baselines import MODEL_NAMES, run_baselines, save_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--k-values", nargs="+", type=int, default=list(DEFAULTS.k_values))
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--dense-model", default=DEFAULTS.dense_model)
    parser.add_argument("--dense-revision", help="Checkpoint revision; default model uses the pinned revision")
    parser.add_argument("--skip-dense", action="store_true")
    parser.add_argument("--batch-size", type=int, default=DEFAULTS.batch_size)
    parser.add_argument("--device", default=DEFAULTS.device)
    parser.add_argument("--cache-dir", default=DEFAULTS.cache_dir)
    parser.add_argument("--max-queries", type=int, help="SMOKE ONLY: first N sorted query IDs, full corpus retained")
    parser.add_argument("--no-download", action="store_true", help="Require local dataset")
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or (args.max_queries is not None and args.max_queries <= 0) or any(k <= 0 for k in args.k_values):
        parser.error("batch size, max queries, and cutoffs must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.runtime import configure_threads
    configure_threads()
    revision = args.dense_revision or (DEFAULTS.dense_revision if args.dense_model == DEFAULTS.dense_model else None)
    settings = replace(DEFAULTS, dense_model=args.dense_model, dense_revision=revision,
                       batch_size=args.batch_size, device=args.device, cache_dir=args.cache_dir,
                       k_values=tuple(sorted(set(args.k_values))))
    corpus, queries, qrels = load_fiqa(args.split, args.data_dir, not args.no_download)
    report = run_baselines(corpus, queries, qrels, split=args.split, models=args.models,
                           k_values=args.k_values, settings=settings, skip_dense=args.skip_dense,
                           max_queries=args.max_queries)
    paths = save_report(report, args.output_dir)
    print(f"{report['mode']} | {report['split']} | {len(corpus)} documents | {report['evaluated_queries']} queries")
    for row in report["models"]:
        print(row["model"], row["status"], row["metrics"] or row["error"])
    print("Saved:", *paths)
    return int(any(row["status"] == "failed" for row in report["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
