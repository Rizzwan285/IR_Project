# 11. Viva questions and FAQ

Short, defensible answers. Numbers refer to the test split unless stated. Chapters in brackets give the full
explanation.

## A. The project

**1. What does your project do, in one sentence?**
It ranks 57,638 community finance answers for any personal-finance question, and compares lexical, neural and
hybrid retrieval on 648 judged test questions; the best model, a dev-tuned weighted fusion of BM25 and a neural
encoder, reaches nDCG@10 0.395. [Ch. 1]

**2. Why this dataset?**
FiQA has train/dev/test judgments (so we can tune honestly), a strong vocabulary gap between questions and
answers (so lexical vs semantic is an interesting comparison), and a size where exact search runs on a laptop.
It is part of BEIR, the standard zero-shot retrieval benchmark, so results are comparable in kind. [Ch. 3]

**3. Is this a question-answering system?**
It is *passage retrieval*: it returns existing answers ranked by relevance. It does not generate text. Adding a
generator on top would make it retrieval-augmented generation (RAG), which is future work.

**4. What is novel here?**
Not a new algorithm. The contribution is a careful, reproducible comparison on one domain: five models, six metric
families, a dev/test protocol, significance testing, agreement analysis, cost measurement, and an interactive tool
to inspect individual questions — plus the finding that equal-vote fusion does not help while weighted fusion does.

## B. Lexical models

**5. Explain TF-IDF.**
Each text becomes a vector over the vocabulary; a word's weight is its count in the text times its rarity across
the corpus (IDF). Vectors are length-normalised and compared by cosine (= dot product). [Ch. 2.4, 5.1]

**6. What exact IDF formula do you use for TF-IDF?**
scikit-learn's smoothed IDF: ln((1 + N)/(1 + df)) + 1, raw term counts, L2 normalisation.

**7. Why is TF-IDF the weakest?**
Linear term frequency, a length bias from cosine normalisation (tiny passages containing one query word score
high — "So: What you do:" ranks 4th for *What is Sensex?*), stopwords still count, and no synonym matching.

**8. Explain BM25.**
A probabilistic ranking function: sum over query terms of IDF × a saturating term-frequency component that is
normalised by passage length. k1 controls saturation, b controls length normalisation. [Ch. 2.5, 5.2]

**9. What do k1 = 1.5 and b = 0.75 mean? Did you tune them?**
k1: with tf = 1, 2, 4, 8 the term factor grows 1.0 → 1.43 → 1.82 → 2.11 and never exceeds 2.5. b = 0.75: mostly
normalise for length. These are the standard defaults; we did not tune them, to keep the baseline standard.
Tuning them on dev would be a fair extension.

**10. Why does BM25 beat TF-IDF?**
Saturation stops repeated words from dominating, and explicit length normalisation removes TF-IDF's bias towards
very short passages. +32% nDCG@10, p < 0.001.

**11. Why does "is" get a higher BM25 IDF than "what"?**
rank_bm25 computes ln((N − n + 0.5)/(n + 0.5)), which is negative for words in more than half the passages; it
replaces negative values with 0.25 × average IDF = 2.399. *is* hits that floor; *what* (0.986) does not. It is a
library behaviour, which is also why our BM25 is not identical to Lucene's.

**12. Why is BM25 the slowest model (216 ms)?**
The library scores all 57,638 passages in pure Python for each query term. With an inverted index (Lucene,
Pyserini) it would take about a millisecond. It is an implementation artefact, not a property of BM25.

**13. Did you remove stopwords or stem?**
No, by default. BM25's IDF already down-weights common words, and keeping standard preprocessing keeps the
baselines comparable. Both are configurable in `config.py` and recorded in every report.

## C. Dense retrieval

**14. Explain dense retrieval.**
A neural encoder maps the question and each passage to 384-dimensional vectors so that related meanings are close;
the score is their cosine similarity. Passages are encoded once offline; only the question is encoded at query time
(bi-encoder). [Ch. 2.6, 5.3]

**15. Which model, and why?**
`all-MiniLM-L6-v2`: small (6 layers), fast on CPU, trained on about a billion sentence pairs, widely used as a
sentence-similarity baseline. Pinned to an exact revision for reproducibility.

**16. Did you train or fine-tune it?**
No. We use it as published. Fine-tuning on FiQA's 5,500 training questions is the obvious next step.

**17. Why does Dense beat BM25 by 70%?**
FiQA questions and answers use different words for the same idea (*home loan* vs *mortgage*). Exact matching cannot
bridge that; embeddings can — cos("home loan", "mortgage") = 0.72.

**18. Where does Dense fail?**
Exact rare terms and jargon (*cost basis*, tickers, form numbers) — e.g. #10601 *Bitcoin Cost Basis Purchases*:
BM25 rank 1, Dense rank 14. Also passages beyond 256 word-pieces are truncated.

**19. Is it exact search or approximate?**
Exact: every passage is scored by one matrix-vector product (57,638 × 384), 17 ms per query. An approximate index
(FAISS/HNSW) would only be needed for millions of passages.

**20. Why did encoding take 41 minutes but queries take 17 ms?**
Encoding runs the transformer on 57,638 long passages once (901 batches on a CPU). A query runs it on one short
sentence and then does cheap arithmetic.

**21. How do you avoid re-encoding?**
A content-addressed cache: the file name is a hash of the corpus, the model revision, library version, sequence
length, normalisation and device. Any change creates a new key; corrupted files are rebuilt. [Ch. 4.5]

**22. What is the difference between a bi-encoder and a cross-encoder?**
A bi-encoder encodes question and passage separately (fast, pre-computable). A cross-encoder reads them together
and is more accurate but must run once per (question, passage) pair, so it is only used to rerank a short list. We
did not implement one; it is future work.

## D. Hybrid fusion

**23. Why combine BM25 and Dense?**
They find different passages (top-10 Jaccard ≈ 0.095) and are right on different questions (BM25 still wins 93
questions against Dense). Combining complementary evidence can beat both.

**24. Explain RRF.**
Score = Σ 1/(k + rank) over the lists containing the passage. Uses only ranks, so the incompatible score scales do
not matter. [Ch. 5.5]

**25. Why k = 5 instead of the usual 60?**
We swept k from 1 to 200 on dev; k = 5 was best (0.376 vs 0.337 at k = 60). A small k lets the very top ranks
dominate, which suits a setting where one list (Dense) is much more reliable at the top.

**26. Why does RRF not beat Dense?**
It gives both lists an equal vote, and BM25 is much weaker on FiQA (0.22 vs 0.37), so its mistakes enter the top
results. Every RRF setting was below Dense on dev, and on test the difference is not significant (p = 0.19).

**27. Explain weighted fusion.**
Min-max normalise each list's scores per question to [0, 1], then score = α·BM25 + (1 − α)·Dense with α = 0.3;
missing passages get 0 from that list. [Ch. 5.6]

**28. Why normalise scores?**
BM25 scores are unbounded (tens here), cosines are in [−1, 1]. Without normalisation BM25 would dominate the sum.

**29. Why α = 0.3?**
It maximised dev nDCG@10 (0.411) in a sweep of α = 0, 0.05, …, 1. It was frozen before evaluating test.

**30. Isn't min-max normalisation fragile?**
It is sensitive to the extreme scores in each list (one outlier compresses the rest). Alternatives are z-score
normalisation or rank-based fusion. It worked well here, and the tuning absorbs part of the effect, but it is a
fair criticism.

**31. Why only 100 candidates per component?**
It covers the useful range (Dense Recall@100 = 0.71) and keeps fusion cheap. A passage outside both top-100 lists
cannot be returned by a hybrid.

**32. Does fusion add many new passages?**
No — Recall@100 barely changes (0.706 → 0.703). Fusion mainly *re-orders* the top: it promotes passages that
both models like, and BM25-confident passages that Dense ranked lower.

**33. Why are hybrids slow?**
They run BM25 (216 ms) and Dense (17 ms) plus fusion: ~236 ms. With an inverted-index BM25 they would be ~20 ms.

## E. Evaluation

**34. Why nDCG@10 as the main metric?**
It rewards relevant passages near the top with a log discount, handles any number of relevant passages, is
normalised to [0, 1] per question, matches what a user sees on page one, and is BEIR's standard metric.

**35. Compute nDCG@10 for a question with one relevant passage found at rank 4.**
DCG = 1/log2(5) = 0.431; IDCG = 1; nDCG@10 = 0.431. (This is question #10601 for Hybrid Weighted.)

**36. Why are your absolute scores so low (0.395)?**
Each question has about 2.6 relevant passages among 57,638, and the judgments are incomplete (unjudged good answers
count as wrong). FiQA is known to be hard; what matters is the comparison under identical conditions.

**37. Why is Precision@10 only 0.11?**
With 2.6 relevant passages per question on average, a perfect system could average at most about 0.26.

**38. What is the difference between MAP and MRR?**
MRR looks only at the first relevant passage; MAP averages precision at every relevant passage and divides by all
relevant passages, so it rewards finding all of them early.

**39. Why divide AP by all relevant documents instead of min(R, k)?**
That is trec_eval's `map_cut` definition; it penalises relevant passages not retrieved within k, and keeps us
comparable with standard tools.

**40. How did you compute the metrics?**
P, R, MAP, nDCG with `pytrec_eval` (the reference trec_eval implementation); F1 and MRR from the same ranked lists.
All verified against hand calculations in tests. [Ch. 6.7]

**41. What is macro-averaging?**
Compute the metric per question, then take the plain mean, so each question counts equally.

**42. Did you tune on the test set?**
No. The only tuned settings (α, RRF k) were chosen on the 500 dev questions and frozen in `config.py`; test was then
evaluated once. The tuning script refuses non-dev input. The baselines have no tuned parameters.

**43. Why not use the training set?**
Nothing is trained. It would be used for fine-tuning the encoder or training a learning-to-rank model in future work.

**44. How do you know 7.1% is not luck?**
A paired randomization test over 648 questions with 10,000 sign-flips: p < 0.001, also below the Bonferroni
threshold 0.005 for 10 comparisons. [Ch. 6.9]

**45. Explain the randomization test.**
Under the null hypothesis that the models are equal, the sign of each per-question difference is a coin flip.
Flip signs randomly 10,000 times, recompute the mean difference each time, and count how often it is at least as
large as the observed one; that fraction is p.

**46. Why not a t-test?**
Per-question IR metrics are bounded and very non-normal (many exact 0s and 1s); the randomization test makes no
normality assumption and is the recommended test for IR (Smucker et al., 2007). A t-test usually agrees on data this
size.

**47. What does "better on 150, worse on 110, tied on 388" mean?**
Per-question nDCG@10 comparison of Hybrid Weighted vs Dense. Most ties are questions where both score 0 or both put
the same relevant passage at the same rank.

**48. How did you prevent label leakage?**
Retrievers are built from the corpus only; the search path loads the corpus only; a test asserts that only the
corpus reaches the model factory and that changing the judgments does not change any ranking. [Ch. 4.6]

**49. How did you measure latency?**
`time.perf_counter` around each `retrieve()` call for all 648 questions: includes query encoding and scoring,
excludes metric computation; initialization timed separately; models run sequentially; cache state recorded.

## F. Results and interpretation

**50. Summarise your results.**
Hybrid Weighted 0.395 > Dense 0.369 > Hybrid RRF 0.359 > BM25 0.217 > TF-IDF 0.164 (nDCG@10). Every difference is
significant except Dense vs RRF.

**51. What is the most important insight?**
On a domain with a strong vocabulary gap, meaning-based retrieval is essential, and lexical evidence still helps —
but only as a minority, weighted signal.

**52. Which kinds of questions does each model win?**
Dense: conversational/paraphrased questions (#929, #939). BM25: short keyword questions with specific terms
(#9556 *pre-market trading*, #10601 *cost basis*). The hybrid recovers many lexical wins while keeping semantic ones
(#5085: 0.29 / 0.32 → 1.00).

**53. What about the questions no model answers (174)?**
No relevant passage in any model's top 10. Plausible causes: answers truncated by the 256-word-piece limit,
ambiguous short questions, and unjudged good answers. Targets for reranking, passage splitting or query expansion.

**54. If you had one more week?**
A cross-encoder reranker on the top-100 fused candidates (Recall@100 is 0.71 but nDCG@10 only 0.39, so good
passages are retrieved but ranked too low), then fine-tuning the encoder on the training split.

**55. What are the limitations?**
rank_bm25 is not Lucene BM25; 256-word-piece truncation; no fine-tuning; tuning on 500 dev questions; single-run
latencies; incomplete judgments; one embedding model tried.

## G. The application and engineering

**56. Why Streamlit?**
Fast to build interactive data apps in Python, re-uses the project's modules directly, and is suitable for a demo
and analysis tool.

**57. How is the app fast after the first search?**
Corpus, indexes and reports are cached once per server process (`st.cache_resource`); hybrids reuse the cached
BM25 and Dense objects.

**58. What does the Query explorer show that the Search page cannot?**
Accuracy. A live question has no judgments; the explorer replays judged test questions from the saved report and
marks the correct passages.

**59. What were the bugs you fixed in the UI?**
Invisible text on dark-mode laptops (CSS for dark mode on a forced light background — fixed with a single explicit
light theme), and old results staying under a newly typed question (the question box was in a form — fixed with
live search and results labelled with their question).

**60. How do you make sure the code is correct?**
97 offline tests: hand-calculated metrics and fusion, the retriever contract for all models, cache invalidation, no
label leakage, report handling, HTML escaping, and the real Streamlit pages. [Ch. 10]

**61. How would someone reproduce your numbers?**
Clone, install from the lock file, run the five commands in Chapter 9 §9.3; or unpack the artifact bundle. Every
report records data hashes, settings and environment.

**62. Can it be deployed?**
Yes, as a Docker container on Hugging Face Spaces (free tier: 2 vCPU, 16 GB). It uses 1.15 GB of memory there and
reuses the shipped embedding cache. [DEPLOYMENT.md]

## H. Tricky questions

**63. Isn't comparing to a non-fine-tuned dense model unfair to BM25?**
Neither is tuned on FiQA: BM25 uses default parameters, MiniLM its published weights. Both are "zero-shot", which is
exactly BEIR's setting.

**64. Couldn't the hybrid's gain come from tuning α on data similar to test?**
α was chosen on dev, which is a separate set of questions; test was evaluated once. The gain on dev (+5.8%) and on
test (+7.1%) are consistent, which suggests it is not overfitting.

**65. Why report RRF if it doesn't help?**
Because it is a standard method and the negative result is informative: it shows *why* the weighting matters.
Hiding it would be selective reporting.

**66. Your scores are not comparable to BEIR's published FiQA numbers. Why?**
Different BM25 implementation (rank_bm25 vs Lucene), different encoders, and possibly different evaluation details.
We do not claim comparability with published tables; all comparisons are internal and under identical conditions.

**67. Two of your Dense rankings changed between runs. Is that a problem?**
No: two questions swapped near-tied passages deep in the top 100 because of float32 rounding (difference 2.4 ×
10⁻⁷); every metric was identical.

**68. Why do scores have different ranges across models in the app?**
Each model has its own scale (cosine ≤ 1, BM25 unbounded, fused ≤ 1). Scores rank passages within one model only;
they are not probabilities and not comparable across models.

**69. A TF-IDF result shows "0/3 key terms". How was it retrieved?**
It matched a stopword (e.g. *what*) that the key-term badge does not count but TF-IDF does score — and as a very
short passage it got a high cosine. It illustrates TF-IDF's length bias.

**70. Why not use an approximate nearest-neighbour index?**
At 57,638 passages exact search takes 17 ms and gives exact results; ANN trades accuracy for speed and only pays off
at much larger scales.
