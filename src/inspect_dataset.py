"""CLI for actual corpus and per-split statistics."""
import argparse
import json
import statistics
from pathlib import Path
from config import DATA_DIR, OUTPUT_DIR
from src.data_loader import SPLITS, load_corpus, read_records, read_qrels
from src.preprocessing import TextPreprocessor
from src.base_models.utils import document_text, corpus_fingerprint


def summarize_dataset(data_dir=DATA_DIR, download=True):
    corpus = load_corpus(data_dir, download)
    root = Path(data_dir) / "fiqa"
    queries = read_records(root / "queries.jsonl")
    tokenize = TextPreprocessor()
    vocabulary, lengths = set(), []
    for doc in corpus.values():
        tokens = tokenize(document_text(doc))
        vocabulary.update(tokens)
        lengths.append(len(tokens))
    summary = {
        "dataset": "fiqa", "documents": len(corpus), "total_queries": len(queries),
        "corpus_sha256": corpus_fingerprint(corpus),
        "average_document_tokens": statistics.mean(lengths),
        "average_query_tokens": statistics.mean(len(tokenize(q)) for q in queries.values()),
        "vocabulary_size": len(vocabulary),
        "empty_or_missing_titles": sum(not d["title"].strip() for d in corpus.values()),
        "empty_passages": sum(not document_text(d) for d in corpus.values()),
        "duplicate_document_ids": 0, "duplicate_query_ids": 0,
        "validation": "Strict raw-file validation; duplicate IDs or judgments abort inspection.",
        "tokenization": "lowercase Unicode word tokens; no stopwords/stemming/lemmatization",
        "splits": {},
    }
    for split in SPLITS:
        path = root / "qrels" / f"{split}.tsv"
        if not path.exists():
            summary["splits"][split] = {"status": "unavailable"}
            continue
        qrels = read_qrels(path, corpus, queries)
        counts = [sum(v > 0 for v in rels.values()) for rels in qrels.values()]
        summary["splits"][split] = {
            "status": "available", "queries": len(qrels),
            "evaluated_queries": sum(n > 0 for n in counts),
            "judgments": sum(len(rels) for rels in qrels.values()),
            "duplicate_judgments": 0,
            "relevant_per_query": {"mean": statistics.mean(counts), "median": statistics.median(counts),
                                   "min": min(counts), "max": max(counts)},
            "average_query_tokens": statistics.mean(len(tokenize(queries[q])) for q in qrels),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    summary = summarize_dataset(args.data_dir, not args.no_download)
    target = Path(args.output_dir) / "dataset_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
