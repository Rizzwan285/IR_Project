import json
import pytest
from src.data_loader import load_fiqa, load_corpus, read_records
from src.inspect_dataset import summarize_dataset


def test_splits_and_statistics(dataset_dir):
    corpus, queries, qrels = load_fiqa("dev", dataset_dir, download=False)
    assert list(queries) == ["q2"]
    assert qrels == {"q2": {"02": 1}}
    assert "01" in corpus
    summary = summarize_dataset(dataset_dir, download=False)
    assert summary["documents"] == 4
    assert summary["total_queries"] == 2
    assert summary["splits"]["dev"]["relevant_per_query"]["mean"] == 1
    assert summary["empty_or_missing_titles"] == 2


def test_missing_and_invalid_files(dataset_dir):
    with pytest.raises(ValueError, match="split"):
        load_fiqa("validation", dataset_dir)
    (dataset_dir / "fiqa/qrels/test.tsv").unlink()
    with pytest.raises(FileNotFoundError):
        load_fiqa("test", dataset_dir, download=False)
    assert load_corpus(dataset_dir, download=False)  # Search does not require qrels.


@pytest.mark.parametrize("bad_line", ['{"_id":"01","text":"duplicate"}', '{"text":"no id"}', '{"_id":"x","text":12}', 'invalid json'])
def test_bad_corpus_rejected(dataset_dir, bad_line):
    path = dataset_dir / "fiqa/corpus.jsonl"
    with path.open("a") as f:
        f.write("\n" + bad_line)
    with pytest.raises(ValueError, match="corpus.jsonl:"):
        load_corpus(dataset_dir, False)


@pytest.mark.parametrize("row", ["q1\tmissing\t1", "missing\t01\t1", "q1\t01\t2", "q1\t01\t1\nq1\t01\t1"])
def test_invalid_judgments(dataset_dir, row):
    (dataset_dir / "fiqa/qrels/test.tsv").write_text("query-id\tcorpus-id\tscore\n" + row + "\n")
    with pytest.raises(ValueError):
        load_fiqa("test", dataset_dir, False)


def test_null_missing_titles_and_empty_text(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text('\n'.join(json.dumps(row) for row in [{"_id": "1", "text": ""}, {"_id": "2", "title": None, "text": "bonds"}]))
    assert read_records(path, True)["1"] == {"title": "", "text": ""}
    assert read_records(path, True)["2"]["title"] == ""


def test_no_network_when_disabled(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_fiqa(data_dir=tmp_path, download=False)


@pytest.mark.parametrize("title", [0, False, [], {}])
def test_non_string_titles_are_rejected(tmp_path, title):
    path = tmp_path / "corpus.jsonl"
    path.write_text(json.dumps({"_id": "1", "title": title, "text": "bonds"}))
    with pytest.raises(ValueError, match="title must be a string"):
        read_records(path, True)
