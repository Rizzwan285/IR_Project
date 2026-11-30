# Local execution record

Everything below was produced on this machine: Linux, Python 3.12.3, AMD Ryzen 5 5600H (12 logical CPUs),
CPU-only PyTorch 2.15.0. No number is copied from the reference SciDocs project or from published BEIR tables.

## Verification performed

- Installed all dependencies into `.venv`; `pip check` reported no broken requirements.
- `python -m pytest -q`: **97 tests passed**. The suite is fully offline — synthetic corpora, a mocked
  dense encoder, no dataset download and no checkpoint download. It covers strict data loading, preprocessing,
  all five retrievers (including hand-calculated RRF and weighted-fusion examples and the hybrid score
  breakdown), dense cache reuse and invalidation, independently hand-calculated metric examples, the paired
  randomization test, top-k overlap, dev-only fusion tuning (which refuses a test report), failure and skip
  reporting, report serialization, figure generation, relevance-label isolation, the dashboard's
  report-reading layer and real Streamlit interactions on all seven pages.
- Loaded the official FiQA archive and generated `outputs/dataset_summary.json` from the actual files.
- Compared the validated test corpus, queries and qrels against BEIR `GenericDataLoader`: exact equality.
- Loaded the pinned MiniLM checkpoint (`c9745ed1d9f207416be6d2e6f8de32d1f16199bf`) on CPU; 384 dimensions,
  maximum sequence length 256.
- **Live = offline fusion.** Re-fusing the saved BM25 and Dense test rankings offline with the tuner's code
  reproduces both live hybrid rankings exactly (0 mismatching queries out of 648 for each hybrid).
- **Reproducibility.** The five-model run reproduced the earlier three-baseline run exactly: TF-IDF and BM25
  rankings are identical; Dense metrics are identical, with two queries swapping near-tied passages lower in
  the top-100 because of float32 rounding (largest score difference 2.4 × 10⁻⁷).
- Ran the Streamlit interface and exercised all seven pages and every dashboard tab in a real browser (Chrome,
  with the operating system in dark mode): no exceptions and no console errors.

## Dataset, as actually loaded

57,638 passages, 6,648 queries, 17,110 judgments (train 5,500 queries / 14,166 judgments; dev 500 / 1,238;
test 648 / 1,706). All 57,638 titles are empty. 38 passages are empty and are retained with their original
IDs. No duplicate document IDs, query IDs or judgments. Mean passage length 138.478 lexical tokens;
vocabulary 80,426 types. Every test query has at least one positive judgment, so all 648 are evaluated and
none are excluded.

## Protocol: dev for choices, test for reporting

No model is trained. The only tuned settings are the two fusion parameters, chosen on the **dev** split and
frozen in `config.py` before the test evaluation:

```bash
python -m src.evaluation.run_baselines --split dev --models tfidf bm25 dense --device cpu --output-dir outputs/dev
python -m src.evaluation.tune_fusion            # reads outputs/dev, writes outputs/fusion_tuning_dev.json
```

Each component proposes its top-100 candidates. The sweep re-fuses those saved dev rankings offline and selects
by dev nDCG@10 (ties go to the smaller value). Dev baselines: TF-IDF 0.1783, BM25 0.2284, Dense 0.3881.

| Weighted fusion, BM25 weight α | 0.0 | 0.1 | 0.2 | 0.25 | **0.3** | 0.35 | 0.4 | 0.5 | 0.7 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev nDCG@10 | 0.3881 | 0.3959 | 0.4074 | 0.4095 | **0.4108** | 0.4091 | 0.4058 | 0.3860 | 0.2958 | 0.2284 |

| RRF constant k | 1 | **5** | 10 | 20 | 40 | 60 | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev nDCG@10 | 0.3745 | **0.3760** | 0.3707 | 0.3614 | 0.3444 | 0.3367 | 0.3326 | 0.3327 |

α = 0 is pure Dense and α = 1 pure BM25. A small lexical share helps; RRF stays below Dense for every k on dev,
a prediction the test results confirm.

## Full test-split benchmark

Single serial run, all five models, full corpus, every required cutoff:

```bash
python -m src.evaluation.run_baselines --split test --k-values 1 3 5 10 20 100 --device cpu
```

Mode `full-split-full-corpus` · 648 evaluated queries · 57,638 documents · all five models `success`.
Best value per column in bold.

| Model | Precision@10 | Recall@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.0502 | 0.2118 | 0.0756 | 0.2043 | 0.1172 | 0.1638 |
| BM25 | 0.0619 | 0.2780 | 0.0943 | 0.2703 | 0.1597 | 0.2167 |
| Dense (MiniLM-L6-v2) | 0.1045 | 0.4413 | 0.1564 | 0.4451 | 0.2914 | 0.3687 |
| Hybrid RRF (k = 5) | 0.1025 | 0.4438 | 0.1543 | 0.4260 | 0.2782 | 0.3586 |
| Hybrid Weighted (α = 0.3) | **0.1113** | **0.4684** | **0.1660** | **0.4741** | **0.3147** | **0.3947** |

| Model | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | nDCG@20 | nDCG@100 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.1389 | 0.1370 | 0.1472 | 0.1638 | 0.1823 | 0.2264 | 0.4632 |
| BM25 | 0.2022 | 0.1831 | 0.1949 | 0.2167 | 0.2372 | 0.2675 | 0.4737 |
| Dense (MiniLM-L6-v2) | 0.3472 | 0.3318 | 0.3450 | 0.3687 | 0.3943 | 0.4393 | **0.7061** |
| Hybrid RRF (k = 5) | 0.3179 | 0.3161 | 0.3296 | 0.3586 | 0.3854 | 0.4260 | 0.6925 |
| Hybrid Weighted (α = 0.3) | **0.3827** | **0.3512** | **0.3680** | **0.3947** | **0.4199** | **0.4577** | 0.7025 |

| Model | Initialization (s) | Mean query (ms) | Median (ms) | p95 (ms) | Total retrieval (s) | Cached embeddings |
|---|---:|---:|---:|---:|---:|---|
| TF-IDF | 3.28 | 14.5 | 14.7 | 17.2 | 9.4 | n/a |
| BM25 | 3.35 | 216.2 | 207.1 | 369.2 | 140.1 | n/a |
| Dense (MiniLM-L6-v2) | 4.64 | 17.0 | 16.5 | 19.7 | 11.0 | yes |
| Hybrid RRF (k = 5) | 4.56 | 235.3 | 226.7 | 387.7 | 152.5 | yes |
| Hybrid Weighted (α = 0.3) | 4.48 | 235.7 | 227.0 | 392.2 | 152.7 | yes |

Timing follows the `timing_definition` recorded in the report. Initialization covers model loading and index
or cache preparation and excludes dataset loading; a hybrid's initialization builds its own BM25 index and
loads the Dense cache (the process had already imported the encoder libraries, which the first Dense
initialization paid for). Query latency is end-to-end per query and **includes dense query encoding**; for a
hybrid it includes both component searches and fusion. It excludes metric computation. There are no warmup
queries and models run sequentially. Absolute timings vary between runs with CPU load and thread settings
(an earlier run measured Dense at 72 ms per query); the ordering is what matters.

## Statistical significance

Two-sided paired randomization (sign-flip) test on per-query nDCG@10, 10,000 permutations per pair
(`src/evaluation/analysis.py`). With 10 pairs the Bonferroni threshold is p < 0.005. "A / tie / B" counts the
test queries on which each model scores higher.

| Comparison (A vs B) | Δ nDCG@10 (A − B) | Relative | p-value | A better / tie / B better |
|---|---:|---:|---:|---|
| TF-IDF vs BM25 | −0.0529 | −24.4% | < 0.001 | 89 / 376 / 183 |
| TF-IDF vs Dense | −0.2049 | −55.6% | < 0.001 | 65 / 227 / 356 |
| TF-IDF vs Hybrid RRF | −0.1949 | −54.3% | < 0.001 | 37 / 260 / 351 |
| TF-IDF vs Hybrid Weighted | −0.2309 | −58.5% | < 0.001 | 38 / 238 / 372 |
| BM25 vs Dense | −0.1520 | −41.2% | < 0.001 | 93 / 227 / 328 |
| BM25 vs Hybrid RRF | −0.1419 | −39.6% | < 0.001 | 45 / 285 / 318 |
| BM25 vs Hybrid Weighted | −0.1780 | −45.1% | < 0.001 | 58 / 248 / 342 |
| Dense vs Hybrid RRF | +0.0101 | +2.8% | 0.193 | 210 / 294 / 144 |
| Dense vs Hybrid Weighted | −0.0260 | −6.6% | < 0.001 | 110 / 388 / 150 |
| Hybrid RRF vs Hybrid Weighted | −0.0361 | −9.1% | < 0.001 | 80 / 344 / 224 |

Every difference is significant after Bonferroni correction except Dense vs Hybrid RRF.

## Agreement between models

Mean Jaccard overlap of top-10 sets over the 648 test queries:

| | TF-IDF | BM25 | Dense | Hybrid RRF | Hybrid Weighted |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 1.000 | 0.273 | 0.093 | 0.226 | 0.142 |
| BM25 | 0.273 | 1.000 | 0.095 | 0.410 | 0.173 |
| Dense | 0.093 | 0.095 | 1.000 | 0.406 | 0.741 |
| Hybrid RRF | 0.226 | 0.410 | 0.406 | 1.000 | 0.545 |
| Hybrid Weighted | 0.142 | 0.173 | 0.741 | 0.545 | 1.000 |

The two lexical models agree with each other about three times more than either agrees with Dense. Weighted
fusion stays close to Dense (0.74) and borrows a few passages from BM25; RRF sits halfway between them.

## Dense encoding cost

The full-corpus encoding is the one genuinely expensive step. Encoding all 57,638 passages on this CPU took
**41 minutes** (901 batches of 64, roughly 2.8 s per batch) and produced an 88 MB `.npz` cache in
`.cache/embeddings/`. Every later run — including the benchmark above and the Streamlit interface — reuses it
and initializes in a few seconds. The cache key hashes the corpus content, checkpoint, resolved revision,
maximum sequence length, library version, normalization and device, so a changed corpus or model cannot
silently reuse the wrong embeddings.

## Other runs kept on disk

`outputs/dev/` holds the dev-split baseline run used for tuning. `outputs/smoke/` holds a five-query
development run labeled `smoke-query-subset-full-corpus`; its scores come from five queries and must not be
presented as test-set results. `outputs/lexical/` holds an earlier lexical-only test run whose quality metrics
match the tables above exactly but whose timings were inflated by CPU contention.

## Interpretation

Pretrained dense retrieval improves nDCG@10 over BM25 by about 70% relative. FiQA questions and their answer
passages share little surface vocabulary, so exact term matching is weak, and an embedding model trained for
semantic similarity transfers well even with no fine-tuning. BM25 beats TF-IDF throughout, as its
term-frequency saturation and document-length normalisation predict.

Weighted fusion is the best model on every metric at k = 10 and on nDCG at every cutoff. BM25 plausibly contributes
exact-term evidence — names, tickers, form numbers, jargon — that the encoder sometimes misses. In the Query
explorer, the "Hybrid beats Dense" filter lists 81 test questions where the hybrid's nDCG@10 exceeds Dense's by at least 0.15.
Fusion only helps in proportion, though: RRF gives the weak BM25 list an equal vote and gains nothing over
Dense. Dense keeps a marginally higher Recall@100 (0.7061 vs 0.7025): the hybrid re-orders the top of the list
more than it widens the candidate pool.

The latency ordering is not the quality ordering. TF-IDF and Dense are both fast per query: one cached
57,638 × 384 float32 matrix product is cheap. `rank_bm25` scores the whole corpus in pure Python per query,
which makes BM25, and therefore both hybrids, the slowest here. That is a property of this library choice
rather than of the BM25 model; a compiled inverted index would reverse it.

## Limitations

- Absolute scores depend on the pinned checkpoint and on library versions; small floating-point differences
  are expected across devices.
- `rank_bm25` implements its own IDF floor (`epsilon`) and is not Lucene BM25, so these BM25 numbers are not
  directly comparable to Lucene-based published figures.
- The dense model truncates input at 256 tokens. Longer passages are cut; there is no passage splitting.
- Fusion settings were selected on 500 dev queries; the dev optimum need not be the test optimum. No parameter
  was tuned on the test split.
- Timings are single-run wall-clock measurements, not confidence intervals.
- 174 of the 648 test questions have no relevant passage in any model's top-10; these are the clearest
  candidates for future work (reranking, query expansion, a domain-tuned encoder).
