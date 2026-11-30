# Local execution record

Everything below was produced on this machine: Linux, Python 3.12.3, AMD Ryzen 5 5600H (12 logical CPUs),
CPU-only PyTorch 2.15.0. No number is copied from the reference SciDocs project or from published BEIR tables.

## Verification performed

- Installed all dependencies into `.venv`; `pip check` reported no broken requirements.
- `python -m pytest -q`: **74 tests passed**. The suite is fully offline — synthetic corpora, a mocked
  dense encoder, no dataset download and no checkpoint download. It covers strict data loading, preprocessing,
  all three retrievers, dense cache reuse and invalidation, independently hand-calculated metric examples,
  failure and skip reporting, report serialization, figure generation, relevance-label isolation, the
  dashboard's report-reading layer and real Streamlit page interactions.
- Loaded the official FiQA archive and generated `outputs/dataset_summary.json` from the actual files.
- Compared the validated test corpus, queries and qrels against BEIR `GenericDataLoader`: exact equality.
- Loaded the pinned MiniLM checkpoint (`c9745ed1d9f207416be6d2e6f8de32d1f16199bf`) on CPU; 384 dimensions,
  maximum sequence length 256.
- Ran the Streamlit interface and exercised all four pages in a real browser: search, side-by-side comparison,
  evaluation dashboard and dataset information. No console or page errors.

## Dataset, as actually loaded

57,638 passages, 6,648 queries, 17,110 judgments (train 5,500 queries / 14,166 judgments; dev 500 / 1,238;
test 648 / 1,706). All 57,638 titles are empty. 38 passages are empty and are retained with their original
IDs. No duplicate document IDs, query IDs or judgments. Mean passage length 138.478 lexical tokens;
vocabulary 80,426 types. Every test query has at least one positive judgment, so all 648 are evaluated and
none are excluded.

## Full test-split benchmark

Single serial run, all three models, full corpus, every required cutoff:

```bash
python -m src.evaluation.run_baselines --split test --models tfidf bm25 dense \
  --k-values 1 3 5 10 20 100 --device cpu
```

Mode `full-split-full-corpus` · 648 evaluated queries · 57,638 documents · all three models `success`.

| Model | Precision@10 | Recall@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.0502 | 0.2118 | 0.0756 | 0.2043 | 0.1172 | 0.1638 |
| BM25 | 0.0619 | 0.2780 | 0.0943 | 0.2703 | 0.1597 | 0.2167 |
| Dense (MiniLM-L6-v2) | 0.1045 | 0.4413 | 0.1564 | 0.4451 | 0.2914 | 0.3687 |

| Model | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | nDCG@20 | nDCG@100 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.1389 | 0.1370 | 0.1472 | 0.1638 | 0.1823 | 0.2264 |
| BM25 | 0.2022 | 0.1831 | 0.1949 | 0.2167 | 0.2372 | 0.2675 |
| Dense (MiniLM-L6-v2) | 0.3472 | 0.3318 | 0.3450 | 0.3687 | 0.3943 | 0.4393 |

Recall@100 reaches 0.4632 (TF-IDF), 0.4737 (BM25) and 0.7061 (Dense), so a deep candidate pool from the dense
model would leave substantial headroom for a future reranking stage.

| Model | Initialization (s) | Mean query (ms) | Median (ms) | p95 (ms) | Total retrieval (s) | Cached embeddings |
|---|---:|---:|---:|---:|---:|---|
| TF-IDF | 4.96 | 18.9 | 18.9 | 24.3 | 12.2 | n/a |
| BM25 | 5.03 | 257.6 | 233.7 | 464.3 | 166.9 | n/a |
| Dense (MiniLM-L6-v2) | 4.50 | 72.4 | 88.3 | 97.8 | 46.9 | yes |

Timing follows the `timing_definition` recorded in the report. Initialization covers model loading and index
or cache preparation and excludes dataset loading. Query latency is end-to-end per query and **includes dense
query encoding**; it excludes metric computation. There are no warmup queries and models run sequentially.

## Dense encoding cost

The full-corpus encoding is the one genuinely expensive step. Encoding all 57,638 passages on this CPU took
**41 minutes** (901 batches of 64, roughly 2.8 s per batch) and produced an 88 MB `.npz` cache in
`.cache/embeddings/`. Every later run — including the benchmark above and the Streamlit interface — reuses it
and initializes in about 4.5 s. The cache key hashes the corpus content, checkpoint, resolved revision,
maximum sequence length, library version, normalization and device, so a changed corpus or model cannot
silently reuse the wrong embeddings.

## Smoke run

A five-query development run against the full corpus is saved separately in `outputs/smoke/`. It is labeled
`smoke-query-subset-full-corpus` in the report and is flagged as such in the dashboard. Its scores come from
five queries and must not be presented as test-set results.

A lexical-only test run, executed earlier while the first dense encoding occupied the CPU, remains in
`outputs/lexical/`. Its quality metrics match the table above exactly, but its timings are inflated by that
CPU contention, which is why the serial run above is the reported one.

## Interpretation

Pretrained dense retrieval wins on every metric at every cutoff, improving nDCG@10 over BM25 by about 70%
relative. FiQA questions and their answer passages share little surface vocabulary, so exact term matching is
weak, and an embedding model trained for semantic similarity transfers well even with no fine-tuning. BM25
beats TF-IDF throughout, as its term-frequency saturation and document-length normalisation predict.

The latency ordering is not the quality ordering. TF-IDF is the fastest per query. Dense is next, because one
cached 57,638 x 384 float32 matrix multiplication is cheap relative to `rank_bm25`'s pure-Python per-query
scoring loop, which makes BM25 the slowest here. That is a property of this library choice rather than of the
BM25 model; a compiled inverted index would reverse it. Dense also carries the large one-off encoding cost
above, which the other two do not.

## Limitations

- Absolute scores depend on the pinned checkpoint and on library versions; small floating-point differences
  are expected across devices.
- `rank_bm25` implements its own IDF floor (`epsilon`) and is not Lucene BM25, so these BM25 numbers are not
  directly comparable to Lucene-based published figures.
- The dense model truncates input at 256 tokens. Longer passages are cut; there is no passage splitting.
- No parameter was tuned on the test split. Defaults come from `config.py`; the development split is reserved
  for any future tuning.
