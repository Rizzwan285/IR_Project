"""Validated BEIR FiQA JSONL/TSV loading without silently overwriting IDs."""
import csv
import json
import logging
from pathlib import Path
from config import DATA_DIR

FIQA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
SPLITS = ("train", "dev", "test")
log = logging.getLogger(__name__)


def ensure_dataset(data_dir=DATA_DIR, download=True):
    root = Path(data_dir) / "fiqa"
    if root.exists():
        # Partial local data is an error, never silently overwritten by a download.
        return root
    if not download:
        raise FileNotFoundError(f"FiQA directory missing: {root}")
    from beir import util
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    util.download_and_unzip(FIQA_URL, str(data_dir))
    return root


def read_records(path, corpus=False):
    records = {}
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                doc_id = row["_id"]
                if not isinstance(doc_id, str) or not doc_id:
                    raise ValueError("_id must be a nonempty string")
                if doc_id in records:
                    raise ValueError(f"duplicate ID {doc_id!r}")
                if not isinstance(row["text"], str):
                    raise ValueError("text must be a string")
                if corpus:
                    title = row.get("title")
                    title = "" if title is None else title
                    if not isinstance(title, str):
                        raise ValueError("title must be a string or null")
                    records[doc_id] = {"title": title, "text": row["text"]}
                else:
                    if not row["text"].strip():
                        raise ValueError("query text must not be empty")
                    records[doc_id] = row["text"]
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def read_qrels(path, corpus, queries):
    qrels = {}
    with Path(path).open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise ValueError(f"{path}: expected query-id, corpus-id, score TSV header")
        for line_number, row in enumerate(reader, 2):
            try:
                qid, did = row["query-id"], row["corpus-id"]
                score = int(row["score"])
                if score not in (0, 1):
                    raise ValueError("FiQA requires binary relevance (0 or 1)")
                if qid not in queries or did not in corpus:
                    raise ValueError(f"unknown query/document reference: {qid!r}/{did!r}")
                if did in qrels.get(qid, {}):
                    raise ValueError(f"duplicate judgment: {qid}/{did}")
                qrels.setdefault(qid, {})[did] = score
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not qrels:
        raise ValueError(f"{path}: no relevance judgments")
    return qrels


def load_corpus(data_dir=DATA_DIR, download=True):
    """Search-only path: never loads qrels."""
    root = ensure_dataset(data_dir, download)
    corpus = read_records(root / "corpus.jsonl", corpus=True)
    empty = sum(not (d["title"] + d["text"]).strip() for d in corpus.values())
    if empty:
        log.warning("Retaining %s empty passages with original IDs", empty)
    return corpus


def load_fiqa(split="test", data_dir=DATA_DIR, download=True):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    corpus = load_corpus(data_dir, download)
    root = Path(data_dir) / "fiqa"
    all_queries = read_records(root / "queries.jsonl")
    qrels = read_qrels(root / "qrels" / f"{split}.tsv", corpus, all_queries)
    queries = {qid: all_queries[qid] for qid in sorted(qrels)}
    return corpus, queries, qrels


def load_judgments(split, corpus, data_dir=DATA_DIR):
    """Evaluation/display path only: queries and qrels of one split, validated against a loaded corpus.

    Used by the Query explorer to show the answer key next to saved benchmark rankings.
    Its output is never passed to a retriever.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    root = Path(data_dir) / "fiqa"
    all_queries = read_records(root / "queries.jsonl")
    qrels = read_qrels(root / "qrels" / f"{split}.tsv", corpus, all_queries)
    return {qid: all_queries[qid] for qid in sorted(qrels)}, qrels
