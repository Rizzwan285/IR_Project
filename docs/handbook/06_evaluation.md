# 6. Evaluation methodology

How we decide that one model is better than another, and why the numbers can be trusted.

## 6.1 The test-collection method (Cranfield paradigm)

Since the 1960s Cranfield experiments, IR systems have been compared on a **test collection**:

1. a fixed corpus (57,638 passages),
2. a set of questions (648 test questions),
3. relevance judgments saying which passages answer which question (1,706 test judgments).

Every system ranks the corpus for every question; a metric compares each ranking with the judgments; the
metric is averaged over questions. Because the collection is fixed, the comparison is fair and repeatable.

**What it cannot tell you:** the judgments are incomplete. A passage nobody judged counts as non-relevant even
if it is actually a good answer. All models are penalised the same way, so *comparisons* stay fair, but the
absolute numbers underestimate quality, one reason why nDCG@10 ≈ 0.4 is a normal score on FiQA.

## 6.2 Notation

For one question: R = number of relevant passages (judged 1); rel(i) = 1 if the passage at rank i is relevant,
else 0; k = cutoff. Ranks beyond the returned list, and unjudged passages, count as non-relevant.

## 6.3 The six metric families

### Precision@k: "how much of the first page is useful?"

$$P@k = \frac{1}{k}\sum_{i=1}^{k}\mathrm{rel}(i)$$

Always divided by k, even if fewer than k results were returned.

### Recall@k: "how much of what exists did we find?"

$$R@k = \frac{1}{R}\sum_{i=1}^{k}\mathrm{rel}(i)$$

### F1@k: balance of the two

$$F_1@k = \frac{2\,P@k\,R@k}{P@k + R@k}\quad(0\text{ if both are }0)$$

Computed per question and then averaged (so it is *not* the harmonic mean of the averaged P and R).

### MRR@k: "how far down is the first correct answer?"

$$\mathrm{RR}@k = \frac{1}{\text{rank of the first relevant passage}}\quad(0\text{ if none in the top }k)$$

MRR is the mean of RR over questions. It models a user who stops at the first good answer.

### MAP@k: precision at every relevant hit

$$\mathrm{AP}@k = \frac{1}{R}\sum_{i=1}^{k} P@i\cdot\mathrm{rel}(i)$$

MAP is the mean of AP. The denominator is **all R relevant passages**, not min(R, k), matching trec_eval's
`map_cut`, so missing relevant passages are penalised.

### nDCG@k: the headline metric

$$\mathrm{DCG}@k = \sum_{i=1}^{k}\frac{\mathrm{rel}(i)}{\log_2(i+1)},\qquad
\mathrm{nDCG}@k = \frac{\mathrm{DCG}@k}{\mathrm{IDCG}@k}$$

IDCG@k is the DCG of the ideal ranking (all relevant passages first). The logarithmic discount means rank 1
counts 1.0, rank 2 counts 0.63, rank 3 0.5, rank 10 0.29. nDCG = 1 means a perfect ordering.

**Why nDCG@10 is the primary metric:** it rewards putting relevant passages *high*, handles any number of
relevant passages, is normalised to [0, 1] per question, and k = 10 is what a user sees on the first page. It is
also the standard metric for BEIR, so it is the comparable number.

## 6.4 Worked example 1 (the hand-calculated unit test)

Relevant passages: {b, d, e} (R = 3). The model returns [a, b, c, d]; *e* is never retrieved.

| Rank i | Passage | rel(i) | P@i | Discount 1/log2(i+1) |
|---:|---|---:|---:|---:|
| 1 | a | 0 | 0/1 | 1.000 |
| 2 | **b** | 1 | 1/2 | 0.631 |
| 3 | c | 0 | 1/3 | 0.500 |
| 4 | **d** | 1 | 2/4 | 0.431 |

- P@4 = 2/4 = **0.5**; P@10 = 2/10 = **0.2** (divided by 10 even though only 4 results exist)
- R@4 = 2/3 = **0.667**
- F1@4 = 2 × 0.5 × 0.667 / (0.5 + 0.667) = **0.571** (= 4/7)
- RR@4 = 1/2 = **0.5** (first relevant at rank 2); RR@1 = **0**
- AP@4 = (P@2 + P@4) / 3 = (0.5 + 0.5) / 3 = **0.333**, divided by all 3 relevant, including *e*
- DCG@4 = 0.631 + 0.431 = 1.062; IDCG@4 = 1 + 0.631 + 0.5 = 2.131 (three relevant at ranks 1 to 3);
  nDCG@4 = **0.498**

These exact values are asserted in `tests/test_metrics.py`.

## 6.5 Worked example 2 (a real FiQA question)

Test question **#10601** *"Bitcoin Cost Basis Purchases"*, one relevant passage (#568064).

| Model | Rank of the relevant passage | P@10 | R@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 1 | 0.1 | 1.0 | 0.182 | 1.0 | 1.0 | **1.000** |
| Hybrid Weighted | 4 | 0.1 | 1.0 | 0.182 | 0.25 | 0.25 | **0.431** |
| Dense | 14 | 0 | 0 | 0 | 0 | 0 | **0.000** |

Hybrid: DCG = 1/log2(5) = 0.431; IDCG = 1 (one relevant passage) → nDCG@10 = 0.431. Dense found the passage at
rank 14, so it scores 0 at k = 10 but nDCG@20 = 1/log2(15) = 0.256, cutoffs matter.

## 6.6 Macro-averaging

Every metric is computed **per question** and then averaged with equal weight per question
(macro-average). A question with 15 relevant passages counts the same as a question with 1. The per-question
values are saved in the report, which is what makes significance testing and the Query explorer possible.

## 6.7 Implementation details (`src/evaluation/metrics.py`)

- **Precision, Recall, MAP, nDCG** are computed by `pytrec_eval`, the Python binding of `trec_eval`, the
  reference implementation used by TREC and by BEIR. Using it avoids subtle formula differences.
- **F1 and MRR@k** are computed in our code from the same ranked lists (trec_eval does not provide them at
  cutoffs).
- **Tie order.** trec_eval re-sorts documents by score and breaks ties its own way. To make it respect *our*
  ranking (score desc, then ID asc), the evaluator passes strictly decreasing surrogate scores (N, N−1, …) to
  pytrec_eval. The original scores stay in the JSON report.
- **Validation.** Labels must be integers 0/1; rankings must be sorted, without duplicate IDs, with finite
  scores. Questions whose judgments are all 0 are excluded and listed (none in FiQA test). A judged question
  with no ranking scores 0 on everything.
- **No ID filtering.** Some BEIR code drops passages whose ID equals the question ID. FinSearch does not: in FiQA
  question and passage IDs are independent namespaces (621 ID strings occur in both).

## 6.8 The experimental protocol: train / dev / test

| Split | Questions | What we did with it |
|---|---:|---|
| train | 5,500 | Nothing. No model is trained. (Fine-tuning on it is future work.) |
| dev | 500 | Chose preprocessing, BM25 k1 and b, RRF k, weighted alpha and candidate depth |
| test | 648 | Evaluated with frozen settings. Every reported number. |

The reason: if you choose settings by looking at test scores, you are fitting the test set and the reported
score is optimistically biased. Choosing on dev and confirming on test gives an honest estimate.

The original project tuned only the two fusion settings on dev (alpha = 0.3, k = 5) and used BM25's library
defaults. The presentation branch followed this sequence (details in Chapter 7):

1. Preprocessing ablation on **dev** (six configurations, TF-IDF and BM25).
2. BM25 k1 x b grid on **dev** with the chosen preprocessing.
3. RRF k, alpha and candidate depth on **dev**, re-fusing saved dev rankings with the live `fuse()` code.
4. Write the chosen values into `config.py`.
5. Run all five models on **test** (`outputs/presentation/baseline_eval.json`).

The original test results had already been seen when these experiments started, so step 5 is a *follow-up
evaluation*. The neural model is used as published; nothing is trained.

## 6.9 Statistical significance: is the difference real?

A 7% difference in an average over 648 questions could be luck: maybe the test set happens to contain
questions that suit one model. The **paired randomization test** (also called a permutation or sign-flip test;
the standard test for IR, recommended by Smucker, Allan & Carterette, 2007) checks this.

### The idea, step by step

Comparing model A and model B on metric nDCG@10:

1. For each question i, compute the difference d<sub>i</sub> = A<sub>i</sub> − B<sub>i</sub> (paired: same
   question for both).
2. Observed statistic: the mean difference, |mean(d)|.
3. **Null hypothesis:** A and B are equally good, so for every question it is a coin flip which one did better, 
   the sign of each d<sub>i</sub> is arbitrary.
4. Simulate the null 10,000 times: flip the sign of each d<sub>i</sub> at random and recompute |mean|.
5. p-value = (number of simulations at least as extreme as observed + 1) / (10,000 + 1).

A small p (< 0.05) means: if the models were really equal, a difference this large would almost never appear
by chance. The smallest p this test can report is 1/10,001 ≈ 0.0001.

### Multiple comparisons

With 5 models there are 10 pairs. Testing 10 hypotheses at 0.05 raises the chance of at least one false alarm.
**Bonferroni** tests each pair at 0.05 / 10 = 0.005. **Holm** (used in the app and reports) is less strict but
still safe: sort the p-values, multiply the smallest by 10, the next by 9, and so on, never letting an adjusted
value fall below the previous one. In the final run every pairwise difference is significant after Holm except
**Dense vs Hybrid RRF** (p = 0.114). Not significant means "cannot be separated with this data", not "equal".

### Confidence intervals

For each model's mean nDCG@10 we also report a **95% percentile bootstrap interval**: resample the 648 questions
with replacement 10,000 times (seed 0), compute the mean each time, and take the 2.5th and 97.5th percentiles.
Overlapping intervals of two models do not prove they are equal; the paired test is more sensitive because it
compares the models on the same questions.

### Wins, ties and losses

Alongside p, the dashboard counts per-question outcomes. Hybrid Weighted vs Dense (final run): better on
**193** questions, worse on **133**, tied on **322**. Ties are common because on many questions both models score exactly 0 (no
relevant passage in the top 10) or put the same relevant passage at the same rank.

Implementation: `src/evaluation/analysis.py` (`paired_randomization_test`, fixed seed → reproducible
p-values).

## 6.10 Agreement between models

**Top-k Jaccard overlap**: for one question, |A ∩ B| / |A ∪ B| over the two top-k passage sets; averaged over all
questions. 1 = identical sets, 0 = nothing in common. For BM25 vs Dense at k = 10 it is about **0.1**: the two
families retrieve almost entirely different passages. This *complementarity* is what makes fusion able to help.

## 6.11 Measuring cost

| Quantity | Definition |
|---|---|
| Initialization (s) | Wall time to construct the model: tokenization/indexing, model loading, or embedding-cache loading. Excludes dataset loading. |
| Query latency (ms) | Wall time of one `retrieve()` call: tokenization or query encoding, scoring all passages, sorting. For hybrids: both components + fusion. Excludes metric computation. |
| Mean / median / p95 | Over all 648 test questions. p95 = 95% of questions were at least this fast. |
| Total retrieval (s) | Sum of all query latencies. |
| Cached embeddings | Whether Dense loaded its vectors from the cache (true here), a cold run costs 41 minutes instead. |

The benchmark run itself records single-pass timings without warm-up. The presentation branch adds a dedicated
benchmark (`presentation_experiments latency`): 20 warm-up queries, then 3 passes over the same 648 test
questions for every model in one process, reporting mean, median and p95, with model loading, index building
and the one-time embedding generation reported separately, plus the machine's load average. Timings still vary
with machine load and hardware; the *ordering* is the robust part, and they describe our implementation, not
the algorithms in general.

## 6.12 What every report records (reproducibility)

`outputs/baseline_eval.json` contains: dataset, split, mode (`full-split-full-corpus` or
`smoke-query-subset-full-corpus`), SHA-256 of corpus/queries/qrels, the evaluated question IDs, cutoffs, every
setting, the metric policy text, the timing definition, the environment (Python, OS, CPU, memory, thread
variables, package versions) and, per model: status/error, checkpoint and resolved revision, preprocessing,
hyperparameters, macro metrics, **per-question metrics**, **top-100 rankings with scores**, per-question
latencies and timing summaries. Anyone can recompute any table or chart from it.
