# Local execution record

Everything below was produced on this machine: Linux, Python 3.12.3, AMD Ryzen 5 5600H (12 logical CPUs),
CPU-only PyTorch 2.15.0. No number is copied from the reference SciDocs project or from published BEIR tables.
The full discussion is in [handbook chapter 7](handbook/07_experiments_and_results.md).

## Verification performed (presentation branch)

- `python -m pytest -q`: all tests pass, fully offline (synthetic corpora, mocked encoder).
- **BM25 engine equivalence.** The inverted-index BM25 and `rank_bm25.BM25Okapi` produce bit-identical score
  vectors over all 57,638 passages for all 1,148 dev and test questions, and identical top-100 rankings
  (`outputs/presentation/bm25_equivalence.json`).
- **Original numbers reproduced.** The preprocessing ablation at the original settings gives exactly the
  original dev results (TF-IDF 0.1783, BM25 0.2284); Dense test metrics are identical to the original run.
- **Live equals offline.** The live hybrid RRF on dev (0.4015) equals the offline tuning value at the chosen
  settings. For every demo question, the live app returns the same top 10 as the saved final test rankings
  (Dense and Weighted scores within 1e-6, float32 rounding from the thread settings), and every "Why this result?" breakdown adds up to the displayed score.
- **Every page and all 16 Presentation sections** rendered with Streamlit's AppTest against the real artifacts:
  no exceptions, no error messages.
- `python scripts/check_demo.py` passes: dataset, results and embedding cache present, MiniLM loads with the
  Hugging Face hub offline, demo questions behave as verified.
- The original-run claim "174 of 648 test questions have no relevant passage in any model's top 10" was
  re-verified from the original rankings: 174.

## Dataset, as actually loaded

57,638 passages, 6,648 queries, 17,110 judgments (train 5,500 queries / 14,166 judgments; dev 500 / 1,238;
test 648 / 1,706). All 57,638 titles are empty. 38 passages are empty and are retained with their original
IDs. No duplicate document IDs, query IDs or judgments. Mean passage length 138.478 lexical tokens;
vocabulary 80,426 types. Every test query has at least one positive judgment, so all 648 are evaluated.

## Protocol

Dev (500 questions) for every choice, test (648) for reporting. Tuning order: preprocessing ablation, then the
BM25 k1 x b grid, then RRF k, alpha and candidate depth. The original project's test results had been seen
before these experiments, so the final test run is a **follow-up evaluation**.

| Setting | Original | Final | How chosen |
|---|---|---|---|
| Lexical preprocessing | lowercase word tokens | + stopwords + Porter stemming | dev ablation, 6 configurations |
| BM25 k1 / b | 1.5 / 0.75 (library defaults) | 1.0 / 0.5 | dev grid, 30 combinations |
| RRF k | 5 | 5 | dev, 11 values from 1 to 200 |
| Weighted alpha | 0.3 | 0.4 | dev, 0 to 1 in steps of 0.05 |
| Candidates per component | 100 | 200 | dev, 20 / 50 / 100 / 200 |

## Dev experiments

Preprocessing (BM25 dev nDCG@10 at k1 = 1.5, b = 0.75): default 0.2284, stopwords 0.2301, stemming 0.2523,
lemmatization 0.2397, **stopwords + stemming 0.2648**, stopwords + lemmatization 0.2514. TF-IDF: default 0.1783,
best stemming 0.2046, stopwords + stemming 0.2012. At the tuned k1/b the winner is the same (0.2682).

BM25 grid (stopwords + stemming): best k1 = 1.0, b = 0.5, dev nDCG@10 0.2682; original 1.5 / 0.75 gives 0.2648
(+0.003). Worst: b = 0 with k1 = 3.0 (0.1725).

Fusion at 200 candidates: weighted alpha = 0.4, dev nDCG@10 0.4272 (Dense alone 0.3881, BM25 alone 0.2682); RRF
k = 5, 0.4015 (k = 60: 0.3782). Best weighted dev nDCG@10 by depth: 20: 0.4091, 50: 0.4207, 100: 0.4233,
200: 0.4272.

## Follow-up test evaluation

Mode `full-split-full-corpus`, 648 questions, 57,638 passages, all five models `success`.

| Model | P@10 | R@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 | Recall@100 | 95% CI nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| TF-IDF | 0.0532 | 0.2271 | 0.0803 | 0.2102 | 0.1245 | 0.1732 | 0.4885 | 0.153 to 0.195 |
| BM25 | 0.0685 | 0.3084 | 0.1045 | 0.3094 | 0.1895 | 0.2493 | 0.5478 | 0.225 to 0.274 |
| Dense (MiniLM-L6-v2) | 0.1045 | 0.4413 | 0.1564 | 0.4451 | 0.2914 | 0.3687 | 0.7061 | 0.342 to 0.396 |
| Hybrid RRF | 0.1060 | 0.4581 | 0.1598 | 0.4553 | 0.3005 | 0.3803 | 0.7111 | 0.354 to 0.407 |
| **Hybrid Weighted** | **0.1096** | **0.4673** | **0.1642** | **0.4841** | **0.3220** | **0.4008** | **0.7232** | 0.374 to 0.428 |

Significance: paired randomization test on per-question nDCG@10, 10,000 sign flips, Holm correction over 10
pairs. Every difference is significant (Holm p = 0.001) except **Dense vs Hybrid RRF** (p = 0.114). Weighted vs
Dense: +0.032, better on 193 questions, worse on 133, tied on 322.

Warmed-up benchmark (`outputs/presentation/latency_test.json`): 20 warm-up queries, then 3 passes over the same 648 test questions for every model, one process, `retrieve(query, 100)`, BLAS limited to 1 thread and PyTorch to 4 (`src/runtime.py`), AMD Ryzen 5 5600H laptop CPU.

| Model | Mean (ms) | Median (ms) | p95 (ms) | Measurements |
|---|---:|---:|---:|---:|
| TF-IDF | 8.3 | 8.0 | 10.7 | 1,944 |
| BM25 (inverted index) | 2.3 | 2.2 | 4.0 | 1,944 |
| Dense (MiniLM) | 19.3 | 18.7 | 22.0 | 1,944 |
| Hybrid RRF | 27.4 | 27.1 | 35.0 | 1,944 |
| Hybrid Weighted | 31.4 | 31.0 | 38.5 | 1,944 |
| BM25 via rank_bm25 (original engine; 100 questions, 1 pass) | 106.0 | 96.5 | 169.6 | 100 |

One-time costs, not included above: TF-IDF index 5.4 s, BM25 index 5.3 s, MiniLM model load 2.3 s, Dense initialization from the embedding cache 0.8 s. Encoding all 57,638 passages the first time took 41 minutes on this CPU. BM25 with the inverted index is about 46 times faster than the original rank_bm25 path on the
same questions and settings, with identical scores. Without thread limits, Dense measured about 82 ms in a first
attempt because PyTorch and OpenBLAS competed for cores; see Chapter 7.8 of the handbook.

Error analysis: success / ranking failure / retrieval failure per model: TF-IDF 250 / 190 / 208, BM25
318 / 165 / 165, Dense 426 / 137 / 85, RRF 435 / 129 / 84, Weighted 445 / 125 / 78. 159 questions have no
relevant passage in any top 10 (63 in no top 100). On the 244 questions whose relevant passages share less than
half of the question's content words, BM25 averages 0.097 and Dense 0.266.

## Original project run (kept for comparison)

`outputs/baseline_eval.json`, default preprocessing, k1 = 1.5, b = 0.75, RRF k = 5, alpha = 0.3, 100 candidates:

| Model | P@10 | R@10 | F1@10 | MRR@10 | MAP@10 | nDCG@10 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.0502 | 0.2118 | 0.0756 | 0.2043 | 0.1172 | 0.1638 | 0.4632 |
| BM25 | 0.0619 | 0.2780 | 0.0943 | 0.2703 | 0.1597 | 0.2167 | 0.4737 |
| Dense (MiniLM-L6-v2) | 0.1045 | 0.4413 | 0.1564 | 0.4451 | 0.2914 | 0.3687 | 0.7061 |
| Hybrid RRF (k = 5) | 0.1025 | 0.4438 | 0.1543 | 0.4260 | 0.2782 | 0.3586 | 0.6925 |
| Hybrid Weighted (alpha = 0.3) | 0.1113 | 0.4684 | 0.1660 | 0.4741 | 0.3147 | 0.3947 | 0.7025 |

In that run Dense vs RRF was also not significant (p = 0.19), BM25 queries took 216 ms on average (rank_bm25)
and the hybrids 236 ms; Dense 17 ms; TF-IDF 14.5 ms (single pass, no warm-up).

## Dense encoding cost

Encoding all 57,638 passages on this CPU took **41 minutes** (901 batches of 64) and produced an 88 MB `.npz`
cache in `.cache/embeddings/`. Every later run reuses it. The cache key hashes the corpus content, checkpoint,
resolved revision, maximum sequence length, library version, normalization and device.

## Limitations

- One dataset and one pretrained encoder; absolute scores depend on library versions.
- `rank_bm25`'s IDF (epsilon floor) is not Lucene's, so BM25 numbers are not comparable with Lucene-based tables.
- The dense model truncates input at 256 word pieces; there is no passage splitting.
- Settings were selected on 500 dev questions; the test set had been seen before (follow-up evaluation).
- Incomplete relevance judgments; latency measured on one laptop.
