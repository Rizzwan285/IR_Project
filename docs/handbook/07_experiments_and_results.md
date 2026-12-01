# 7. Experiments and results

All numbers come from `outputs/baseline_eval.json` (test run of 2026-11-30, AMD Ryzen 5 5600H, 12 logical CPUs,
Python 3.12.3, CPU-only PyTorch 2.15.0) and `outputs/fusion_tuning_dev.json`. The same tables are in
[RESULTS.md](../RESULTS.md).

## 7.1 Numbers to remember

| | Value |
|---|---|
| Corpus · test questions · dev questions | 57,638 passages · 648 · 500 |
| nDCG@10: TF-IDF / BM25 / Dense / RRF / **Weighted** | 0.164 / 0.217 / 0.369 / 0.359 / **0.395** |
| Dense vs BM25 | +70% relative nDCG@10, p < 0.001 |
| BM25 vs TF-IDF | +32% relative, p < 0.001 |
| Hybrid Weighted vs Dense | +7.1%, p < 0.001; better on 150, worse on 110, tied on 388 questions |
| Hybrid RRF vs Dense | −2.8%, p = 0.19 → not significant |
| Settings chosen on dev | α = 0.3 (BM25 weight), RRF k = 5 |
| Recall@100: Dense / Weighted | 0.706 / 0.703 |
| Mean latency: TF-IDF / Dense / BM25 / hybrids | 15 / 17 / 216 / 236 ms |
| One-off dense encoding | 41 minutes on CPU (cached afterwards) |
| Top-10 overlap BM25 vs Dense | Jaccard 0.095 (TF-IDF vs BM25: 0.273) |
| Questions no model answers in its top 10 | 174 of 648 |

## 7.2 Experiment log

| # | Experiment | Command | Output |
|---|---|---|---|
| 1 | Validate and describe the dataset | `python -m src.inspect_dataset` | `outputs/dataset_summary.json` |
| 2 | Encode the corpus once (part of the first Dense run) | (automatic) | `.cache/embeddings/*.npz`, 41 min |
| 3 | Baselines on **dev** (rankings for tuning) | `run_baselines --split dev --models tfidf bm25 dense --output-dir outputs/dev` | `outputs/dev/baseline_eval.json` |
| 4 | Fusion sweep on **dev** | `python -m src.evaluation.tune_fusion` | `outputs/fusion_tuning_dev.json` |
| 5 | Freeze α = 0.3, k = 5 in `config.py` | (edit) | – |
| 6 | All five models on **test**, once | `run_baselines --split test --k-values 1 3 5 10 20 100` | `outputs/baseline_eval.json` / `.csv` |
| 7 | Figures | `python -m src.evaluation.visualizations` | `outputs/figures/*.png, *.svg` |
| 8 | Checks | offline re-fusion of saved test rankings = live hybrids (0 mismatches); baselines reproduce the earlier run | – |

## 7.3 Dev-split tuning

Dev baselines (nDCG@10): TF-IDF 0.1783, BM25 0.2284, Dense 0.3881.

**Weighted fusion — BM25 weight α** (Dense weight = 1 − α):

| α | 0.0 | 0.1 | 0.2 | 0.25 | **0.3** | 0.35 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev nDCG@10 | 0.3881 | 0.3959 | 0.4074 | 0.4095 | **0.4108** | 0.4091 | 0.4058 | 0.3860 | 0.3407 | 0.2958 | 0.2638 | 0.2284 |

Reading the curve: starting from pure Dense (α = 0), adding a little BM25 helps steadily up to α = 0.3 (+5.8%
on dev). Past α ≈ 0.45 the weak BM25 signal starts to override Dense and quality collapses towards BM25 alone.

**Reciprocal rank fusion — constant k:**

| k | 1 | **5** | 10 | 20 | 30 | 40 | 60 | 80 | 100 | 150 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev nDCG@10 | 0.3745 | **0.3760** | 0.3707 | 0.3614 | 0.3512 | 0.3444 | 0.3367 | 0.3333 | 0.3326 | 0.3327 | 0.3327 |

Every RRF setting stays **below Dense alone** (0.3881). That predicted the test outcome before we looked at test.

## 7.4 Test-split results

648 questions, full corpus, mode `full-split-full-corpus`. Best value per column in bold.

| Model | P@10 | R@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.0502 | 0.2118 | 0.0756 | 0.2043 | 0.1172 | 0.1638 |
| BM25 | 0.0619 | 0.2780 | 0.0943 | 0.2703 | 0.1597 | 0.2167 |
| Dense | 0.1045 | 0.4413 | 0.1564 | 0.4451 | 0.2914 | 0.3687 |
| Hybrid RRF | 0.1025 | 0.4438 | 0.1543 | 0.4260 | 0.2782 | 0.3586 |
| **Hybrid Weighted** | **0.1113** | **0.4684** | **0.1660** | **0.4741** | **0.3147** | **0.3947** |

| Model | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | nDCG@20 | nDCG@100 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.1389 | 0.1370 | 0.1472 | 0.1638 | 0.1823 | 0.2264 | 0.4632 |
| BM25 | 0.2022 | 0.1831 | 0.1949 | 0.2167 | 0.2372 | 0.2675 | 0.4737 |
| Dense | 0.3472 | 0.3318 | 0.3450 | 0.3687 | 0.3943 | 0.4393 | **0.7061** |
| Hybrid RRF | 0.3179 | 0.3161 | 0.3296 | 0.3586 | 0.3854 | 0.4260 | 0.6925 |
| **Hybrid Weighted** | **0.3827** | **0.3512** | **0.3680** | **0.3947** | **0.4199** | **0.4577** | 0.7025 |

How to read the values:

- **P@10 ≈ 0.11** looks tiny, but questions have only 2.6 relevant passages on average. Even a perfect system
  could average at most about 0.26 at k = 10.
- **MRR@10 = 0.474** for the best model: the average of 1/(rank of the first correct answer), with questions that
  have no correct answer in the top 10 counting as 0. For comparison, a system that always put a correct answer
  exactly at rank 2 would score 0.5.
- **nDCG@1 = 0.383**: for 38% of the questions, Hybrid Weighted's first result is a judged-relevant answer.
- **Recall@100 = 0.70**: the right passages are usually *somewhere* in the top 100; the challenge is ranking them
  into the top 10 — the opening for a future reranker.

## 7.5 Cost

| Model | Initialization (s) | Mean query (ms) | Median (ms) | p95 (ms) | Total retrieval (s) | Cached embeddings |
|---|---:|---:|---:|---:|---:|---|
| TF-IDF | 3.28 | 14.5 | 14.7 | 17.2 | 9.4 | n/a |
| BM25 | 3.35 | 216.2 | 207.1 | 369.2 | 140.1 | n/a |
| Dense | 4.64 | 17.0 | 16.5 | 19.7 | 11.0 | yes |
| Hybrid RRF | 4.56 | 235.3 | 226.7 | 387.7 | 152.5 | yes |
| Hybrid Weighted | 4.48 | 235.7 | 227.0 | 392.2 | 152.7 | yes |

- Quality order and speed order differ. Dense is both accurate and fast per query; its price is the one-off
  41-minute encoding.
- BM25's slowness is the pure-Python `rank_bm25` library scoring every passage; it dominates hybrid latency.
- Hybrid initialization builds its own BM25 index and loads the Dense cache; it is no slower than Dense alone
  because the first Dense initialization already paid for importing PyTorch.

## 7.6 Statistical significance (nDCG@10, 10,000 permutations)

| Comparison (A vs B) | Δ (A − B) | Relative | p | A better / tie / B better |
|---|---:|---:|---:|---|
| TF-IDF vs BM25 | −0.0529 | −24.4% | < 0.001 | 89 / 376 / 183 |
| TF-IDF vs Dense | −0.2049 | −55.6% | < 0.001 | 65 / 227 / 356 |
| TF-IDF vs Hybrid RRF | −0.1949 | −54.3% | < 0.001 | 37 / 260 / 351 |
| TF-IDF vs Hybrid Weighted | −0.2309 | −58.5% | < 0.001 | 38 / 238 / 372 |
| BM25 vs Dense | −0.1520 | −41.2% | < 0.001 | 93 / 227 / 328 |
| BM25 vs Hybrid RRF | −0.1419 | −39.6% | < 0.001 | 45 / 285 / 318 |
| BM25 vs Hybrid Weighted | −0.1780 | −45.1% | < 0.001 | 58 / 248 / 342 |
| **Dense vs Hybrid RRF** | +0.0101 | +2.8% | **0.193** | 210 / 294 / 144 |
| Dense vs Hybrid Weighted | −0.0260 | −6.6% | < 0.001 | 110 / 388 / 150 |
| Hybrid RRF vs Hybrid Weighted | −0.0361 | −9.1% | < 0.001 | 80 / 344 / 224 |

("Relative" here is A/B − 1; the "+7.1%" quoted elsewhere is Weighted/Dense − 1 = 0.3947/0.3687 − 1.)

Notice BM25 vs Dense: BM25 still wins on 93 questions. The lexical model is not useless — it is right where
Dense is wrong often enough that fusing them pays off.

## 7.7 Agreement between models (mean top-10 Jaccard)

| | TF-IDF | BM25 | Dense | Hybrid RRF | Hybrid Weighted |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 1.000 | 0.273 | 0.093 | 0.226 | 0.142 |
| BM25 | 0.273 | 1.000 | 0.095 | 0.410 | 0.173 |
| Dense | 0.093 | 0.095 | 1.000 | 0.406 | 0.741 |
| Hybrid RRF | 0.226 | 0.410 | 0.406 | 1.000 | 0.545 |
| Hybrid Weighted | 0.142 | 0.173 | 0.741 | 0.545 | 1.000 |

- The lexical pair agree ~3× more with each other than either agrees with Dense.
- Hybrid Weighted stays close to Dense (0.74) and borrows a few passages from BM25: a gentle correction.
- Hybrid RRF sits exactly halfway (0.41 with each): an equal mix, which is why it inherits too much of BM25's
  noise.

## 7.8 Error analysis: looking at individual questions

The Query explorer groups test questions by outcome (nDCG@10 per question):

| Group | Rule | Questions |
|---|---|---:|
| Semantic wins | Dense − BM25 ≥ 0.4 | 136 |
| Lexical wins | BM25 − Dense ≥ 0.3 | 41 |
| Hybrid beats Dense | Weighted − Dense ≥ 0.15 | 81 |
| Every model misses | no model has a relevant passage in its top 10 | 174 |

Representative cases (nDCG@10 for BM25 / Dense / Hybrid Weighted):

| Question | BM25 | Dense | Weighted | What it shows |
|---|---:|---:|---:|---|
| #929 *Freelancer: Should I start a second bank account?* | 0.00 | 1.00 | 1.00 | Paraphrase: the answer does not reuse the question's words |
| #939 *How to correct a tax return filed electronically and already approved?* | 0.00 | 1.00 | 1.00 | Same — meaning beats matching |
| #9556 *How does pre-market trading work?* | 1.00 | 0.00 | 0.36 | A specific term (*pre-market*) that BM25 matches exactly |
| #10601 *Bitcoin Cost Basis Purchases* | 1.00 | 0.00 | 0.43 | Jargon (*cost basis*): Dense has the answer only at #14; the hybrid lifts it to #4 |
| #5085 *What is vested stock and yearly dividends?* | 0.29 | 0.32 | 1.00 | Both components half-right; together they put the right passage first |

The pattern: Dense wins on conversational and paraphrased questions; BM25 wins on short, keyword-like
questions containing specific financial terms; the weighted hybrid recovers many lexical wins while keeping
Dense's semantic wins.

### The 174 questions nobody answers

For 27% of test questions, no model has a relevant passage in its top 10. Likely reasons (hypotheses, based on
inspecting examples, not measured causes): the relevant answer is long and its key part lies beyond the 256
word-pieces the encoder reads; the question is very short and ambiguous; or a good passage was simply never
judged. These are the natural targets for future work (reranking, passage splitting, query expansion).

## 7.9 Conclusions

1. **Semantic retrieval is the right foundation for FiQA.** A pretrained bi-encoder with no fine-tuning beats
   the best lexical model by 70%, because of the question–answer vocabulary gap.
2. **BM25 > TF-IDF** for the textbook reasons: term-frequency saturation and length normalisation.
3. **Lexical and semantic models are complementary** (top-10 overlap ≈ 10%), so fusion can help…
4. **…but only when weighted.** A dev-tuned 30/70 score fusion is the best model (+7.1%, significant). Equal-vote
   RRF does not improve on Dense.
5. **Cost is a separate axis:** Dense is fast at query time but needs a one-off encoding; BM25's latency here is a
   library artefact.

## 7.10 Limitations

- BM25 uses `rank_bm25`'s variant (ε floor), not Lucene's, so it is not directly comparable to published Lucene
  BM25 numbers on FiQA.
- The neural model truncates at 256 word-pieces; 6,864 passages are longer than 256 tokens.
- No model is fine-tuned on FiQA; the 5,500 training questions are unused.
- The fusion settings were chosen on 500 dev questions; the dev optimum is not guaranteed to be the test optimum.
- Latencies are single runs on one laptop.
- Judgments are incomplete: unjudged good answers count as wrong for every model.
- Only one embedding model was tried.
