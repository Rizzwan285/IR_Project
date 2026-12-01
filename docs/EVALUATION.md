# Evaluation protocol

All models search the same full corpus and use the same sorted query population for the selected split. No labels are passed into retriever constructors, encoders, indexes or query scoring. The evaluation layer alone consumes qrels. Corpus-only vocabulary/IDF fitting and unsupervised document encoding are part of indexing, not supervised training.

Use `dev` for configuration decisions and `test` for final reporting. No model is trained. Tuned settings (lexical preprocessing, BM25 k1 and b, the RRF constant, the weighted-fusion BM25 weight and the candidate depth) are chosen on dev with `python -m src.evaluation.presentation_experiments` and frozen in `config.py` before the test run. Because the original project's test results had already been seen, the presentation-branch test run is reported as a follow-up evaluation. Significance uses a paired randomization test (10,000 sign flips, seed 0) with Holm correction; 95% bootstrap intervals use 10,000 resamples of the questions (seed 0). There is no test-guided tuning. A `--max-queries N` run takes the first N lexicographically sorted evaluable query IDs and keeps the full corpus. Reports and charts explicitly label this deterministic, nonrepresentative smoke sample. There is no implicit corpus subsampling.

## Metrics

For a query with R > 0 relevant documents, let `rel(i)` be 1 if the document at rank i is relevant, else 0. Unretrieved ranks and unjudged documents are treated as nonrelevant. Each query contributes equally to macro averages.

- `Precision@k = sum(rel(i), i=1..k) / k`, including when fewer than k results exist.
- `Recall@k = sum(rel(i), i=1..k) / R`.
- `F1@k = 2 * Precision@k * Recall@k / (Precision@k + Recall@k)`, or zero when both are zero. Reported F1 is the mean of per-query F1 values, not the harmonic mean of aggregate precision and recall.
- `RR@k = 1 / first relevant rank` if that rank is at most k, otherwise zero. `MRR@k` averages these values.
- `AP@k = sum(Precision@i * rel(i), i=1..k) / R`. `MAP@k` is mean AP. The denominator is **all** relevant documents, not `min(R, k)`, matching [trec_eval map_cut](https://github.com/usnistgov/trec_eval/blob/master/m_map_cut.c).
- `DCG@k = sum(rel(i) / log2(i + 1), i=1..k)`; `IDCG@k` puts `min(R,k)` ones first. `nDCG@k = DCG@k / IDCG@k`. With binary labels, linear and exponential gains coincide.

P, Recall, MAP and nDCG use `pytrec_eval` directly, the same underlying standard evaluator [used by BEIR](https://github.com/beir-cellar/beir/blob/main/beir/retrieval/evaluation.py). F1 and cutoff MRR use the returned precision/recall and ranked IDs. Independent hand-calculated tests verify multiple relevant documents, truncated AP, binary nDCG and failure-to-retrieve cases.

The evaluator supplies strictly decreasing rank-surrogate scores to pytrec_eval, preserving the retriever's ascending-ID tie policy; original model scores and ranked lists remain in JSON. This prevents differences between trec_eval's tie ordering and the retrieval interface. Query IDs that equal document IDs are never filtered.

Malformed/nonbinary qrels raise errors. Queries with empty or all-zero judgments are explicitly excluded and listed in reports; queries without qrels are counted as unjudged and excluded. A missing query text or a qrel pointing outside the corpus is an error. Missing/empty rankings for otherwise evaluable queries contribute zero metrics. A run with no evaluable queries is rejected.

## Statistical significance and agreement

`src/evaluation/analysis.py` compares every pair of successful models with a two-sided paired randomization (sign-flip) test on per-query scores: 10,000 random sign assignments of the per-query differences, p = (count of permuted |mean| ≥ observed |mean| + 1) / (trials + 1), deterministic for a fixed seed. The smallest reportable p-value is therefore about 0.0001. With ten model pairs a Bonferroni threshold (0.05 / 10) is also reported. Wins, ties and losses count queries where one model's per-query score is higher. Top-k agreement is the mean Jaccard overlap of two models' top-k document sets over all evaluated queries. Everything is computed from a saved report; nothing re-runs retrieval.

## Timing and reproducibility

`time.perf_counter` measures construction separately from calls to `retrieve`. Initialization includes model loading and embedding computation or cache loading, but excludes dataset download/loading. Dense cache hits and resolved revision are recorded. Cold encoding and cached initialization are not equivalent; inspect `embedding_cache_hit` before comparisons.

Each query timer includes preprocessing, embedding generation for dense, exact scoring, sorting and hit conversion; for a hybrid it includes both component retrievals and fusion. It excludes metric computation and UI decoration. There are no warmup queries. Mean, median and NumPy's interpolated p95 are reported in milliseconds. Retrieval time is the sum of query times in seconds. Models and queries run serially. Timings depend on CPU load, device, thread settings and cache state; they are single-run measurements, not statistical confidence intervals.

Reports contain dataset, split, full/subset mode, corpus/query/qrel hashes, query IDs, settings, checkpoint/revision, preprocessing, hyperparameters, Python/package/platform/CPU and thread environment details, all six metric families at all cutoffs, timing, status and error details. Per-query metrics, original scores and per-query latencies are included in JSON. CSV has one row per model with flattened macro metrics and serialized configuration fields. Failed/skipped models have null metrics, never invented zeros. A failed requested model gives the CLI a nonzero exit code while still saving successful results.

Default outputs are `outputs/baseline_eval.json`, `outputs/baseline_eval.csv` and `outputs/dataset_summary.json`. Re-running into the same directory overwrites the report; use a separate `--output-dir` for every experiment you want to retain. The dense cache is independent of output directories. Keep `requirements.lock` and the report together for reproduction.

## Figures

`python -m src.evaluation.visualizations` writes eight figures in PNG and SVG: grouped metrics, nDCG by k, precision/recall by k, MAP/MRR by k, nDCG vs end-to-end latency, initialization time, the top-10 agreement heatmap, and (when `outputs/fusion_tuning_dev.json` exists) the dev fusion sweep. Labels include split, query count, smoke/full mode, binary/macro definitions and missing-model status. Failed/skipped models are omitted from plotted values and identified in captions. No report means no benchmark plot.
