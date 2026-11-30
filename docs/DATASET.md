# BEIR FiQA-2018

Sources: [official BEIR repository](https://github.com/beir-cellar/beir), [FiQA dataset card](https://huggingface.co/datasets/BeIR/fiqa), [official archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip). The dataset card identifies CC-BY-SA-4.0 licensing; consult its terms before redistributing passages.

The download utility extracts to `<data-dir>/fiqa/`. Existing files are reused. A partially populated directory raises a file-specific error rather than being overwritten. Download/network failures propagate clearly. Supply `download=False` to the loader or `--no-download` to the CLI for offline use.

```
fiqa/
  corpus.jsonl      # _id, title, text (other fields are not invented or required)
  queries.jsonl    # _id, text, across all available splits
  qrels/
    train.tsv
    dev.tsv
    test.tsv
```

`load_fiqa(split="test", data_dir="data")` returns `(corpus, queries, qrels)`. The corpus is a map from original document IDs to title/text records. Queries are filtered to IDs appearing in that split's judgments. Qrels map query IDs to document IDs and binary labels. String IDs remain unchanged, including leading zeroes. The query and document namespaces are independent.

Validation rejects malformed JSON, missing/non-string IDs or text, duplicate IDs, duplicate judgments, invalid binary labels and unknown query/document references. Errors include the file and line. Missing/null titles normalize to an empty string. Empty passage text is permitted, retained and reported. The loader never silently removes documents. Empty query text is invalid. Inspection reports zero duplicates only after raw-file duplicate validation succeeds; detecting a duplicate aborts with its location.

## Actual inspection

Generated locally from the official downloaded archive; see `outputs/dataset_summary.json`. Lengths use lowercase Unicode word tokens (`\b\w+\b`), without stopword removal or stemming. These are lexical token counts, not transformer subword counts.

| Statistic | Observed value |
|---|---:|
| Documents | 57,638 |
| Total queries | 6,648 |
| Empty/missing titles | 57,638 |
| Empty passages | 38 |
| Duplicate document/query IDs | 0 / 0 |
| Average document tokens | 138.478 |
| Average query tokens | 11.066 |
| Corpus vocabulary | 80,426 |

| Split | Queries / evaluated queries | Judgments | Relevant/query mean | Median | Min | Max |
|---|---:|---:|---:|---:|---:|---:|
| Train | 5,500 / 5,500 | 14,166 | 2.576 | 2 | 1 | 23 |
| Dev | 500 / 500 | 1,238 | 2.476 | 2 | 1 | 20 |
| Test | 648 / 648 | 1,706 | 2.633 | 2 | 1 | 15 |

Corpus text/ID SHA-256: `a1e450aa61cedb69583c59deeb8795522089a9c3f6d970b45be85dea5a358d70`.

The data is historical finance Q&A, not verified or current financial advice. Titles, dates, authors and external links are not fabricated. The UI labels records by passage ID.
