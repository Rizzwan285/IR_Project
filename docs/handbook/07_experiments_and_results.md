# 7. Experiments and results

This chapter describes the presentation-branch experiments. Settings were chosen on the **dev** split
(500 questions), frozen in `config.py`, and then evaluated once on the **test** split (648 questions). The
original project's test results had already been looked at, so the new test run is a *follow-up evaluation*,
not a first look. The original artifacts are unchanged:

| Artifact | What it holds |
|---|---|
| `outputs/baseline_eval.json`, `outputs/fusion_tuning_dev.json`, `outputs/dev/` | the original project run (kept for comparison) |
| `outputs/presentation/preprocessing_ablation_dev_*.json` | preprocessing ablation (dev) |
| `outputs/presentation/bm25_grid_dev.json` | BM25 k1 x b grid (dev) |
| `outputs/presentation/fusion_tuning_dev.json` | RRF k, alpha and candidate depth (dev) |
| `outputs/presentation/dev/baseline_eval.json` | final configuration on dev (for the record) |
| `outputs/presentation/baseline_eval.json` | final configuration on test (follow-up evaluation) |
| `outputs/presentation/latency_test.json` | warmed-up, repeated latency benchmark |
| `outputs/presentation/analysis_test.json` | bootstrap intervals, Holm, error analysis, demo questions |
| `outputs/presentation/bm25_equivalence.json` | inverted-index BM25 versus rank_bm25 |

Hardware: AMD Ryzen 5 5600H (12 logical CPUs), Python 3.12.3, CPU-only PyTorch 2.15.0.

## 7.1 Numbers to remember

| | Value |
|---|---|
| Corpus, dev questions, test questions | 57,638 passages, 500, 648 |
| Test nDCG@10: TF-IDF / BM25 / Dense / RRF / **Weighted** | 0.173 / 0.249 / 0.369 / 0.380 / **0.401** |
| Same, original settings | 0.164 / 0.217 / 0.369 / 0.359 / 0.395 |
| Final settings | stopwords + Porter stemming; k1 = 1.0, b = 0.5; RRF k = 5; alpha = 0.4; 200 candidates |
| Original settings | no stopwords or stemming; k1 = 1.5, b = 0.75; RRF k = 5; alpha = 0.3; 100 candidates |
| Weighted vs Dense | +0.032 nDCG@10, Holm p = 0.001, better on 193, worse on 133, tied on 322 questions |
| RRF vs Dense | +0.012, p = 0.114: not significant |
| 95% bootstrap interval, Weighted | 0.374 to 0.428 |
| Questions where no model has a relevant passage in its top 10 | 159 of 648 (original settings: 174) |
| BM25 speed-up from the inverted index | identical scores, about 2 ms instead of about 106 ms per query (46 times faster) |

## 7.2 How the experiments were run

```bash
python -m src.evaluation.presentation_experiments equivalence   # inverted BM25 == rank_bm25 (dev + test)
python -m src.evaluation.presentation_experiments ablation      # preprocessing, k1 = 1.5, b = 0.75
python -m src.evaluation.presentation_experiments bm25-grid --preprocessing stopwords+stemming
python -m src.evaluation.presentation_experiments ablation --k1 1.0 --b 0.5    # robustness check
python -m src.evaluation.presentation_experiments fusion --preprocessing stopwords+stemming --k1 1.0 --b 0.5
# freeze the chosen values in config.py, then:
python -m src.evaluation.run_baselines --split dev  --output-dir outputs/presentation/dev
python -m src.evaluation.run_baselines --split test --output-dir outputs/presentation
python -m src.evaluation.presentation_experiments latency
python -m src.evaluation.presentation_experiments analysis
```

The order matters: preprocessing was chosen first (it changes the vocabulary that k1 and b act on), then
k1 and b, then the fusion settings (which depend on the BM25 rankings). Instead of a full Cartesian product
of every option, each stage fixes the previous choice. As a check, the preprocessing ablation was repeated
at the tuned k1 and b and gave the same winner.

## 7.3 Preprocessing ablation (dev)

Selection rule, fixed before running: keep the default unless another configuration improves **BM25** dev
nDCG@10 by at least 0.005. BM25 decides because it is the lexical half of both hybrids. Results at the
original k1 = 1.5, b = 0.75:

| Configuration | Vocabulary | TF-IDF nDCG@10 | BM25 nDCG@10 | BM25 MAP@10 | BM25 Recall@100 | BM25 index (MB) |
|---|---:|---:|---:|---:|---:|---:|
| default (lowercase word tokens) | 80,426 | 0.1783 | 0.2284 | 0.1787 | 0.4682 | 57.9 |
| + stopwords | 80,113 | 0.1708 | 0.2301 | 0.1798 | 0.4907 | 35.5 |
| + stemming | 59,886 | **0.2046** | 0.2523 | 0.2000 | 0.5094 | 55.4 |
| + lemmatization | 73,897 | 0.1902 | 0.2397 | 0.1876 | 0.4837 | 56.5 |
| **+ stopwords + stemming** (chosen) | 59,748 | 0.2012 | **0.2648** | 0.2085 | 0.5456 | 33.3 |
| + stopwords + lemmatization | 73,673 | 0.1811 | 0.2514 | 0.1988 | 0.5093 | 34.5 |

(Query latency and TF-IDF MAP and Recall for every row are in the JSON file and the dashboard's Tuning tab.) At k1 = 1.0, b = 0.5 the ranking is the same: stopwords + stemming 0.2682, default
0.2297.

What we learned:

- **Stemming helps most.** Porter stemming merges *invest, investing, investment, investor*; the vocabulary
  shrinks by a quarter and many more question words find their passage.
- **Lemmatization helps less** than stemming. WordNet lemmatization (as used here, without part-of-speech
  tags) treats every word as a noun, so *paying* stays *paying*.
- **Stopwords alone barely matter for BM25** (its IDF already gives common words little weight) and slightly
  hurt TF-IDF. Combined with stemming they help BM25, because frequent function words no longer add small
  matches to long passages.
- **Stopwords make the index much smaller**: the BM25 postings shrink from 57.9 MB to 33.3 MB, because the
  most frequent words have the longest postings lists.
- **The stopword list is not finance-aware.** scikit-learn's list removes *not, no, never, interest, bill,
  amount, up, down, more, less*. Despite this the combination was best on average, but it can hurt individual
  questions (a question about "interest" loses its key word).
- TF-IDF alone would have preferred stemming without stopwords (0.2046 vs 0.2012). We kept one shared
  configuration for both lexical models for simplicity; the difference is small.
- Dense retrieval is not preprocessed: MiniLM has its own tokenizer and was trained on natural sentences.

## 7.4 BM25 k1 and b (dev)

The original k1 = 1.5, b = 0.75 were simply the `rank_bm25` library defaults. We searched
k1 in {0.5, 1.0, 1.5, 2.0, 2.5, 3.0} and b in {0, 0.25, 0.5, 0.75, 1.0}, 30 combinations, with stopwords +
stemming, selecting by dev nDCG@10 (ties: closest to the defaults).

| k1 \ b | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---:|---:|---:|---:|---:|
| 0.5 | 0.2032 | 0.2433 | 0.2616 | 0.2635 | 0.2607 |
| **1.0** | 0.2006 | 0.2536 | **0.2682** | 0.2681 | 0.2482 |
| 1.5 | 0.1912 | 0.2501 | 0.2656 | 0.2648 | 0.2430 |
| 2.0 | 0.1855 | 0.2470 | 0.2614 | 0.2573 | 0.2283 |
| 2.5 | 0.1803 | 0.2420 | 0.2563 | 0.2528 | 0.2172 |
| 3.0 | 0.1725 | 0.2374 | 0.2503 | 0.2479 | 0.2035 |

- Best: **k1 = 1.0, b = 0.5** (0.2682) versus the defaults 0.2648: a gain of only **+0.003**. The top of the
  surface is flat; the defaults were already close to the best we tested. These are the best values *among the
  ones tried on this dev set*, not universally optimal values.
- **b = 0** (no length normalization) is clearly worst for every k1: long FiQA passages would otherwise collect
  matches just by being long.
- Large k1 hurts: repeated words keep adding too much.
- `b = 1` could only be evaluated with our inverted-index engine. `rank_bm25` divides 0 by 0 for the 38 empty
  passages at b = 1 and returns NaN scores.

## 7.5 Fusion settings and candidate depth (dev)

Each component's dev rankings (200 deep) were saved once and re-fused offline with the same `fuse()` function
the app uses. For each candidate depth we swept RRF k in {1, 5, 10, 20, 30, 40, 60, 80, 100, 150, 200} and alpha
in 0, 0.05, ..., 1. Dev single models: BM25 0.2682, Dense 0.3881.

| Candidate depth | Best alpha | Weighted nDCG@10 | Best RRF k | RRF nDCG@10 | Mean latency (ms) |
|---:|---:|---:|---:|---:|---:|
| 20 | 0.40 | 0.4091 | 5 | 0.3972 | 94 |
| 50 | 0.35 | 0.4207 | 5 | 0.4010 | 99 |
| 100 | 0.30 | 0.4233 | 5 | 0.4006 | 100 |
| **200** | **0.40** | **0.4272** | **5** | **0.4015** | 108 |

- Depths 20 and 50 were scored only up to cutoff 20, because their fused lists cannot fill a 100-deep ranking.
  Only 100 and 200 were eligible for the final choice; 200 was best (rule: highest weighted dev nDCG@10).
- Deeper lists help weighted fusion because min-max normalization uses the lowest score in each list: a deeper
  list spreads the normalized scores more evenly.
- Latency hardly depends on depth (mostly question encoding). These latencies were measured while another
  process was using the CPU; compare them with each other, not with Section 7.8.
- alpha curve at depth 200: 0.3881 (alpha = 0, Dense only), rising to **0.4272 at alpha = 0.4**, falling to
  0.2682 at alpha = 1 (BM25 only).
- RRF k curve: 0.3934 (k = 1), **0.4015 (k = 5)**, 0.3782 (k = 60, the common default), 0.3687 (k = 200).
- With the improved BM25, **RRF now beats Dense on dev** (0.4015 vs 0.3881). In the original project it did not
  (0.3760 vs 0.3881): a stronger lexical component makes an equal vote less harmful.

Final values written to `config.py`: preprocessing stopwords + stemming, k1 = 1.0, b = 0.5, RRF k = 5,
alpha = 0.4, candidate depth = 200.

## 7.6 Follow-up test evaluation

648 questions, full corpus, `full-split-full-corpus`. Best per column in bold.

| Model | P@10 | R@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.0532 | 0.2271 | 0.0803 | 0.2102 | 0.1245 | 0.1732 | 0.4885 |
| BM25 | 0.0685 | 0.3084 | 0.1045 | 0.3094 | 0.1895 | 0.2493 | 0.5478 |
| Dense | 0.1045 | 0.4413 | 0.1564 | 0.4451 | 0.2914 | 0.3687 | 0.7061 |
| Hybrid RRF | 0.1060 | 0.4581 | 0.1598 | 0.4553 | 0.3005 | 0.3803 | 0.7111 |
| **Hybrid Weighted** | **0.1096** | **0.4673** | **0.1642** | **0.4841** | **0.3220** | **0.4008** | **0.7232** |

Original versus final settings (test nDCG@10):

| Model | Original | Final | Change |
|---|---:|---:|---:|
| TF-IDF | 0.1638 | 0.1732 | +0.0094 |
| BM25 | 0.2167 | 0.2493 | +0.0326 |
| Dense | 0.3687 | 0.3687 | 0 (nothing changed for Dense) |
| Hybrid RRF | 0.3586 | 0.3803 | +0.0217 |
| Hybrid Weighted | 0.3947 | 0.4008 | +0.0061 |

The dev gains carried over to test. The ordering changed: **RRF moved above Dense**, although that difference
is not significant (Section 7.7). Weighted fusion is still the best model and now also has the highest
Recall@100.

## 7.7 Uncertainty and significance

**95% bootstrap intervals** (10,000 resamples of the 648 questions, seed 0):

| Model | nDCG@10 | 95% interval |
|---|---:|---|
| TF-IDF | 0.173 | 0.153 to 0.195 |
| BM25 | 0.249 | 0.225 to 0.274 |
| Dense | 0.369 | 0.342 to 0.396 |
| Hybrid RRF | 0.380 | 0.354 to 0.407 |
| Hybrid Weighted | 0.401 | 0.374 to 0.428 |

The intervals of Dense, RRF and Weighted overlap. That alone does not mean they are equal: the paired test
below compares the models question by question, which removes the large variation between easy and hard
questions.

**Paired randomization test** on per-question nDCG@10 (10,000 sign flips, seed 0), with **Holm correction**
for the 10 comparisons:

| Comparison | Difference | Holm p | A better / tie / B better |
|---|---:|---:|---|
| TF-IDF vs BM25 | -0.076 | 0.001 | 85 / 344 / 219 |
| TF-IDF vs Dense | -0.196 | 0.001 | 75 / 221 / 352 |
| TF-IDF vs RRF | -0.207 | 0.001 | 40 / 244 / 364 |
| TF-IDF vs Weighted | -0.228 | 0.001 | 40 / 236 / 372 |
| BM25 vs Dense | -0.119 | 0.001 | 114 / 233 / 301 |
| BM25 vs RRF | -0.131 | 0.001 | 45 / 296 / 307 |
| BM25 vs Weighted | -0.152 | 0.001 | 52 / 273 / 323 |
| Dense vs RRF | -0.012 | **0.114** | 188 / 300 / 160 |
| Dense vs Weighted | -0.032 | 0.001 | 133 / 322 / 193 |
| RRF vs Weighted | -0.021 | 0.001 | 71 / 398 / 179 |

(0.001 is the smallest Holm-adjusted value possible here: 10 x 1/10,001.) Nine of ten differences are
significant. **Dense vs RRF is not**: the data cannot separate them, which is not the same as proving they are
equal. The bootstrap interval of that difference, -0.026 to +0.002, contains zero.

## 7.8 Latency

Warmed-up benchmark (`outputs/presentation/latency_test.json`): 20 warm-up queries, then 3 passes over the same 648 test questions for every model, one process, `retrieve(query, 100)`, BLAS limited to 1 thread and PyTorch to 4 (`src/runtime.py`), AMD Ryzen 5 5600H laptop CPU.

| Model | Mean (ms) | Median (ms) | p95 (ms) | Measurements |
|---|---:|---:|---:|---:|
| TF-IDF | 8.3 | 8.0 | 10.7 | 1,944 |
| BM25 (inverted index) | 2.3 | 2.2 | 4.0 | 1,944 |
| Dense (MiniLM) | 19.3 | 18.7 | 22.0 | 1,944 |
| Hybrid RRF | 27.4 | 27.1 | 35.0 | 1,944 |
| Hybrid Weighted | 31.4 | 31.0 | 38.5 | 1,944 |
| BM25 via rank_bm25 (original engine; 100 questions, 1 pass) | 106.0 | 96.5 | 169.6 | 100 |

One-time costs, not included above: TF-IDF index 5.4 s, BM25 index 5.3 s, MiniLM model load 2.3 s, Dense initialization from the embedding cache 0.8 s. Encoding all 57,638 passages the first time took 41 minutes on this CPU.

- **BM25 is the fastest model**, because the inverted index only visits passages that contain a query term. On
  the same questions and settings the original `rank_bm25` path takes about 106 ms, so the new engine is
  about 46 times faster, with bit-identical scores. (The equivalence run reported 279 ms against 2.1 ms of
  scoring, but it ran while the machine was busy, so we quote the benchmark above.)
- **TF-IDF** multiplies the whole sparse passage matrix by the query vector and sorts a score for every passage,
  so it is slower than BM25 even though both are lexical.
- **Dense** spends most of its time encoding the question; scoring is one 57,638 x 384 matrix-vector product.
- **Hybrids** run BM25 and Dense and then fuse up to 400 candidates, so they cost roughly the sum of both plus
  a few milliseconds.
- **Threads matter.** The first benchmark attempt, without thread limits, measured Dense at
  82 ms,
  because PyTorch's and OpenBLAS's thread pools competed for the same cores (kept in
  `outputs/presentation/logs/latency_test_run1_contended.json`). Limiting them changed speed only, not results.
- Load average (1, 5, 15 min) was 6.8, 12.7, 11.6 before and 4.0, 8.3, 10.1 after the
  run; another single-threaded job was running on the machine. Absolute times depend on hardware and load; the
  ordering is the robust part. The original run's single-pass timings (BM25 216 ms, Dense 17 ms, hybrids 236 ms)
  were measured without warm-up and with unstemmed queries, so they are not directly comparable.

## 7.9 Error analysis

Every question was classified for each model: **success** (a judged relevant passage in the top 10),
**ranking failure** (one in the top 100 but not the top 10), **retrieval failure** (none in the top 100).

| Model | Success | Ranking failure | Retrieval failure |
|---|---:|---:|---:|
| TF-IDF | 250 | 190 | 208 |
| BM25 | 318 | 165 | 165 |
| Dense | 426 | 137 | 85 |
| Hybrid RRF | 435 | 129 | 84 |
| Hybrid Weighted | 445 | 125 | 78 |

- **159 questions** have no judged relevant passage in any model's top 10 (the original project reported 174,
  which we re-verified from the original rankings). **63** of them have none in any top 100.
- FiQA lists only a few relevant passages per question (2.6 on average). Some "failures" are probably good
  answers that nobody judged.

**By question type** (mean nDCG@10; the rules are simple and reproducible, see `analysis_test.json`):

| Group | Questions | TF-IDF | BM25 | Dense | RRF | Weighted |
|---|---:|---:|---:|---:|---:|---:|
| short (7 tokens or fewer) | 141 | 0.149 | 0.223 | 0.291 | 0.329 | 0.340 |
| long (15 tokens or more) | 144 | 0.178 | 0.262 | 0.369 | 0.391 | 0.407 |
| contains a number | 73 | 0.175 | 0.237 | 0.336 | 0.339 | 0.358 |
| financial abbreviation | 142 | 0.227 | 0.313 | 0.450 | 0.454 | 0.463 |
| high keyword overlap (50% or more) | 404 | 0.219 | 0.341 | 0.430 | 0.474 | 0.488 |
| low keyword overlap (under 50%) | 244 | 0.098 | 0.097 | **0.266** | 0.224 | 0.257 |

Keyword overlap is the largest share of the question's content words found in any one judged relevant passage.
The last two rows are the clearest result of the error analysis: when the answer uses the question's words,
the hybrids are best; when it does not (**vocabulary mismatch**), lexical models collapse to about 0.10 and
Dense is best, with the hybrids slightly behind because BM25 adds noise.

**Patterns, with the shortest real example of each** (final test rankings):

| Pattern | Questions | Example |
|---|---:|---|
| BM25 beats Dense by 0.3 or more | 53 | "How does pre-market trading work?" (BM25 1.00, Dense 0.00) |
| Dense beats BM25 by 0.3 or more | 174 | "What is meant by 'priced in'?" (Dense 0.77, BM25 0.00) |
| Weighted beats both components by 0.1 or more | 66 | "How do you determine the dividend payout date for Mutual Funds?" (BM25 0.31, Dense 0.20, Weighted 0.82) |
| Weighted at least 0.2 below its best component | 61 | "Making money through CFD" (TF-IDF 0.80, BM25 0.61, Dense 0.18, Weighted 0.31) |
| RRF at least 0.2 below Dense | 62 | "What is meant by 'priced in'?" |
| Every model misses the top 10 | 159 | "Freelancing Tax implication" |

## 7.10 Verified demonstration questions

The live demo uses questions whose behaviour was checked on the final saved rankings, and the app was checked
to produce exactly those rankings live (identical top 10, score difference 0):

| Purpose | Question | What happens |
|---|---|---|
| Keywords win | How does pre-market trading work? | BM25 puts a relevant passage at rank 1; Dense has none in its top 100 |
| Meaning wins | Where does the money go when I buy stocks? | Dense rank 1; BM25 none in its top 100 |
| Fusion wins | How do you determine the dividend payout date for Mutual Funds? | BM25 rank 3, Dense rank 7, both hybrids rank 1 |
| Everyone fails | Freelancing Tax implication | no judged passage in any top 100 |

## 7.11 Conclusions

1. On FiQA, meaning-based retrieval (Dense) is far better than keyword retrieval, because questions and
   answers often use different words.
2. Fusing BM25 with Dense is better still: weighted fusion is the best model on every metric at k = 10, and
   significantly better than Dense.
3. Dev tuning mostly helped through preprocessing (stemming). k1 and b changed little; the library defaults
   were already near the best values tested.
4. RRF's equal vote is harmless only when the lexical model is strong enough; it moved above Dense once BM25
   improved, but not significantly.
5. Averages hide a lot: every model has its own wins, and about a quarter of the questions defeat all five.

## 7.12 Limitations

- One dataset, one language, one pretrained encoder (not adapted to finance).
- 500 dev questions for tuning; small differences on dev may not transfer.
- The test set had been seen before in the original project; the new numbers are a follow-up evaluation.
- Incomplete relevance judgments.
- Latency measured on one laptop CPU; other implementations or hardware will differ.
- `rank_bm25`'s IDF (with its epsilon floor) differs from Lucene's, so our BM25 numbers are not directly
  comparable with published Lucene BM25 results.

## 7.13 Hyperparameter provenance

Where every important setting comes from (the same table is in the app's Methods and Evaluation pages,
generated from `src/ui/provenance.py`). "Tuned on dev" values are the best among those tried on the 500 dev
questions; library defaults and model properties were not tuned.

| Parameter | Original | Final | Controls | Source | Search range | Selection |
|---|---|---|---|---|---|---|
| Lexical preprocessing | lowercase, word tokens | lowercase, word tokens, stopwords removed, Porter stemming | How text becomes index terms (TF-IDF and BM25 only) | tuned on dev | 6 configurations (stopwords, stemming, lemmatization and combinations) | BM25 dev nDCG@10, must beat the default by 0.005 |
| TF-IDF weighting | raw tf x smoothed idf, L2 norm | unchanged | Term weights and vector length | library default | - | scikit-learn TfidfVectorizer defaults |
| IDF smoothing (TF-IDF) | ln((1+N)/(1+df)) + 1 | unchanged | Avoids division by zero, keeps every IDF positive | library default | - | smooth_idf=True |
| BM25 k1 | 1.5 | 1.0 | Term frequency saturation: how much repeated words keep adding | tuned on dev | k1 in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] x b in [0.0, 0.25, 0.5, 0.75, 1.0] (30 points) | dev nDCG@10 (original value was the rank_bm25 default) |
| BM25 b | 0.75 | 0.5 | Document length normalization (0 = none, 1 = full) | tuned on dev | k1 in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] x b in [0.0, 0.25, 0.5, 0.75, 1.0] (30 points) | dev nDCG@10 (original value was the rank_bm25 default) |
| BM25 epsilon | 0.25 | 0.25 | Floor for negative IDF of words in over half the passages | library default | - | rank_bm25 default |
| Dense model | all-MiniLM-L6-v2 | unchanged | Pretrained sentence encoder | engineering choice | - | small, CPU-friendly, widely used general-purpose encoder; pinned revision |
| Embedding dimensions | 384 | 384 | Length of each embedding vector | pretrained model property | - | fixed by the MiniLM architecture |
| Max input length | 256 word pieces | unchanged | Longer passages are truncated before encoding | pretrained model property | - | model configuration |
| Encoding batch size | 64 | 64 | Passages encoded at once; speed and memory only | engineering choice | - | fits CPU memory; does not change the embeddings |
| RRF constant k | 5 | 5 | How quickly a lower rank stops counting | tuned on dev | [1, 5, 10, 20, 30, 40, 60, 80, 100, 150, 200] | dev nDCG@10, ties to the smaller value |
| Weighted fusion alpha | 0.3 | 0.4 | BM25 share of the fused score (Dense gets 1 - alpha) | tuned on dev | 0 to 1 in steps of 0.05 | dev nDCG@10, ties to the smaller value |
| Candidate depth | 100 | 200 | Passages each component passes to fusion | tuned on dev | [20, 50, 100, 200] | best weighted dev nDCG@10 among depths >= 100 |
| Evaluation cutoffs | [1, 3, 5, 10, 20, 100] | unchanged | Ranks at which metrics are computed | evaluation protocol | - | nDCG@10 is the primary metric (BEIR convention) |
| Significance test | paired randomization, 10,000 flips, seed 0 | same, plus Holm correction | Whether a difference could be luck of the queries | evaluation protocol | - | standard IR test (Smucker et al., 2007) |
| Bootstrap intervals | none | 95%, 10,000 resamples, seed 0 | Uncertainty of each mean score | evaluation protocol | - | percentile bootstrap over queries |
