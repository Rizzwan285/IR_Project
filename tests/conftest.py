import json
import numpy as np
import pytest


@pytest.fixture
def corpus():
    return {"01": {"title": "Bonds", "text": "bonds pay interest"},
            "02": {"title": "Stocks", "text": "stocks dividends"},
            "03": {"title": "", "text": "bank loans credit"},
            "04": {"title": "", "text": "insurance premiums"}}


class MockEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        return np.array([[text.lower().count("bond"), text.lower().count("stock"), 0.1] for text in texts], dtype=np.float32)


@pytest.fixture
def encoder():
    return MockEncoder()


@pytest.fixture
def dataset_dir(tmp_path, corpus):
    root = tmp_path / "fiqa"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text("\n".join(json.dumps({"_id": d, **v}) for d, v in corpus.items()))
    (root / "queries.jsonl").write_text('\n'.join(json.dumps({"_id": q, "text": t}) for q, t in [("q1", "bonds"), ("q2", "stocks")]))
    for split, qid, did in [("train", "q1", "01"), ("dev", "q2", "02"), ("test", "q1", "01")]:
        (root / "qrels" / f"{split}.tsv").write_text(f"query-id\tcorpus-id\tscore\n{qid}\t{did}\t1\n")
    return tmp_path
