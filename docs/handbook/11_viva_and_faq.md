# 11. Viva questions and FAQ

Short, defensible answers. Numbers refer to the final configuration on the test split unless stated (Chapter 7). A shorter list, in the order of the presentation, is at the end of [docs/script.md](../script.md). Chapters in brackets give the full
explanation.

## A. The project

**1. What does your project do, in one sentence?**
It ranks 57,638 community finance answers for any personal-finance question, and compares lexical, neural and
hybrid retrieval on 648 judged test questions; the best model, a dev-tuned weighted fusion of BM25 and a neural
encoder, reaches nDCG@10 0.401. [Ch. 1]

**2. Why this dataset?**
FiQA has train/dev/test judgments (so we can tune honestly), a strong vocabulary gap between questions and
answers (so lexical vs semantic is an interesting comparison), and a size where exact search runs on a laptop.
It is part of BEIR, the standard zero-shot retrieval benchmark, so results are comparable in kind. [Ch. 3]

**3. Is this a question-answering system?**
It is *passage retrieval*: it returns existing answers ranked by relevance. It does not generate text. Adding a
generator on top would make it retrieval-augmented generation (RAG), which is future work.

**4. What is novel here?**
Not a new algorithm. The contribution is a careful, reproducible comparison on one domain: five models, six metric
families, dev-only tuning of preprocessing, BM25 and fusion, significance tests and confidence intervals, error
analysis, an exact inverted-index BM25, and an app that explains every score.

## B. Lexical models

**5. Explain TF-IDF.**
Each text becomes a vector over the vocabulary; a word's weight is its count in the text times its rarity across
the corpus (IDF). Vectors are length-normalised and compared by cosine (= dot product). [Ch. 2.4, 5.1]

**6. What exact IDF formula do you use for TF-IDF?**
scikit-learn's smoothed IDF: ln((1 + N)/(1 + df)) + 1, raw term counts, L2 normalisation.

**7. Why is TF-IDF the weakest?**
Raw term frequency is unbounded, cosine normalization favours very short passages, and only exact (stemmed)
words match. With the original settings a 4-token passage, "So: What you do:", ranked 4th for *What is Sensex?*
because *what* was a large share of it. Stopword removal now removes such matches.

**8. Explain BM25.**
A probabilistic ranking function: sum over query terms of IDF × a saturating term-frequency component that is
normalised by passage length. k1 controls saturation, b controls length normalisation. [Ch. 2.5, 5.2]

**9. What do k1 and b mean, and where did their values come from?**
k1 controls saturation: with k1 = 1.0 the term factor for tf = 1, 2, 4, 8 is 1.0, 1.33, 1.6, 1.78 and never
exceeds 2. b controls length normalization: 0 means none, 1 means full. The original project used the rank_bm25
defaults (1.5, 0.75). We then searched 30 combinations on dev; k1 = 1.0, b = 0.5 was best, only 0.003 better
than the defaults. These are the best values we tried on this dev set, not universal optima. [Ch. 7.4]

**10. Why does BM25 beat TF-IDF?**
Saturation stops repeated words from dominating, and explicit length normalization removes TF-IDF's bias towards
very short passages. Test nDCG@10 0.249 vs 0.173, Holm p = 0.001.

**11. Why could "is" get a higher BM25 IDF than "what"?**
rank_bm25 computes ln((N - n + 0.5)/(n + 0.5)), which is negative for words in more than half the passages; it
replaces negative values with 0.25 x average IDF. With the original settings *is* hit that floor and so weighed more
than *what*. With stopword removal both words are now dropped. It is a library behaviour that our inverted-index
engine reproduces exactly, and it is why our BM25 is not identical to Lucene's.

**12. Was BM25 slow? How did you fix it?**
In the original version it was (about 220 ms per question): rank_bm25 scores all 57,638 passages in pure Python for
each query term. We replaced the scoring with an inverted index that visits only passages containing a query term.
It gives bit-identical scores (checked on all 1,148 dev and test questions) and takes about 2 ms per question,
against about 106 ms for rank_bm25 with the same (stemmed) queries, about 46 times faster.

**13. Did you remove stopwords or stem?**
Yes, after testing. On dev, stopwords plus Porter stemming gave the best BM25 nDCG@10 (0.265 vs 0.228 for the
default) among six configurations, so both lexical models use it. Dense gets the raw text. The stopword list
also removes *not* and *interest*, a known weakness. [Ch. 7.3]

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
bridge that; embeddings can, cos("home loan", "mortgage") = 0.72.

**18. Where does Dense fail?**
Exact rare terms and jargon (*cost basis*, tickers, form numbers), e.g. #10601 *Bitcoin Cost Basis Purchases*:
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
They find different passages (top-10 Jaccard about 0.1) and are right on different questions (BM25 still beats Dense
on 114 test questions). Combining complementary evidence can beat both.

**24. Explain RRF.**
Score = Σ 1/(k + rank) over the lists containing the passage. Uses only ranks, so the incompatible score scales do
not matter. [Ch. 5.5]

**25. Why k = 5 instead of the usual 60?**
We swept k from 1 to 200 on dev; k = 5 was best (0.4015 vs 0.3782 at k = 60). A small k lets the very top ranks
dominate, which suits a setting where one list (Dense) is much more reliable at the top.

**26. Does RRF beat Dense?**
Slightly, but not significantly: 0.380 vs 0.369 on test, p = 0.114. In the original version, with a weaker BM25, it
was below Dense. RRF gives both lists an equal vote, so it depends on the weaker list being good enough.

**27. Explain weighted fusion.**
Min-max normalize each list's scores per question to [0, 1], then score = alpha x BM25 + (1 - alpha) x Dense with
alpha = 0.4; a passage missing from a list gets 0 from it. [Ch. 5.6]

**28. Why normalise scores?**
BM25 scores are unbounded (tens here), cosines are in [−1, 1]. Without normalisation BM25 would dominate the sum.

**29. Why alpha = 0.4?**
It maximised dev nDCG@10 (0.4272) in a sweep of alpha = 0, 0.05, ..., 1 at the chosen candidate depth, and was
frozen before the test run. The original version chose 0.3 the same way with 100 candidates.

**30. Isn't min-max normalisation fragile?**
It is sensitive to the extreme scores in each list (one outlier compresses the rest). Alternatives are z-score
normalisation or rank-based fusion. It worked well here, and the tuning absorbs part of the effect, but it is a
fair criticism.

**31. Why 200 candidates per component?**
We tested 20, 50, 100 and 200 on dev. 200 was best for weighted fusion (0.4272 vs 0.4233 at 100), at almost no
extra cost. Depths below 100 cannot fill a 100-deep ranking, so they were only compared at cutoffs up to 20.

**32. Does fusion add many new passages?**
Somewhat: Recall@100 rises from 0.706 (Dense) to 0.723 (Weighted). Mostly, fusion re-orders the top: it promotes
passages that both models like, and BM25-confident passages that Dense ranked lower.

**33. Why are hybrids the slowest?**
They run both components and then fuse, so their latency is roughly BM25 plus Dense (Chapter 7.8).

## E. Evaluation

**34. Why nDCG@10 as the main metric?**
It rewards relevant passages near the top with a log discount, handles any number of relevant passages, is
normalised to [0, 1] per question, matches what a user sees on page one, and is BEIR's standard metric.

**35. Compute nDCG@10 for a question with one relevant passage found at rank 4.**
DCG = 1/log2(5) = 0.431; IDCG = 1; nDCG@10 = 0.431.

**36. Why are your absolute scores so low (0.401)?**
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
No. Preprocessing, k1, b, RRF k, alpha and candidate depth were chosen on the 500 dev questions and frozen in
`config.py`; test was then evaluated. The tuning code refuses non-dev input. We had seen the original version's
test results, so we call the new test run a follow-up evaluation.

**43. Why not use the training set?**
Nothing is trained. It would be used for fine-tuning the encoder or training a learning-to-rank model in future work.

**44. How do you know Weighted's gain over Dense is not luck?**
A paired randomization test over 648 questions with 10,000 sign flips: Holm-adjusted p = 0.001. The 95% bootstrap
interval of the difference is +0.019 to +0.046, which excludes zero. [Ch. 7.7]

**45. Explain the randomization test.**
Under the null hypothesis that the models are equal, the sign of each per-question difference is a coin flip.
Flip signs randomly 10,000 times, recompute the mean difference each time, and count how often it is at least as
large as the observed one; that fraction is p.

**46. Why not a t-test?**
Per-question IR metrics are bounded and very non-normal (many exact 0s and 1s); the randomization test makes no
normality assumption and is the recommended test for IR (Smucker et al., 2007). A t-test usually agrees on data this
size.

**47. What does "better on 193, worse on 133, tied on 322" mean?**
Per-question nDCG@10 of Hybrid Weighted vs Dense. Most ties are questions where both score 0 or both put the same
relevant passage at the same rank.

**48. How did you prevent label leakage?**
Retrievers are built from the corpus only; the search path loads the corpus only; a test asserts that only the
corpus reaches the model factory and that changing the judgments does not change any ranking. [Ch. 4.6]

**49. How did you measure latency?**
`time.perf_counter` around each `retrieve(query, 100)` call, after 20 warmup queries, 3 passes over all 648 test
questions, one process; it includes preprocessing, question encoding, scoring, sorting and fusion. Index building
and model loading are reported separately. [Ch. 7.8]

## F. Results and interpretation

**50. Summarise your results.**
Hybrid Weighted 0.401 > Hybrid RRF 0.380 > Dense 0.369 > BM25 0.249 > TF-IDF 0.173 (nDCG@10). Nine of ten pairwise
differences are significant after Holm correction; Dense vs RRF is not.

**51. What is the most important insight?**
On a domain with a strong vocabulary gap, meaning-based retrieval is essential, and lexical evidence still helps, 
but only as a minority, weighted signal.

**52. Which kinds of questions does each model win?**
Dense: paraphrased questions whose answers use other words ("Where does the money go when I buy stocks?", "What is
meant by 'priced in'?"). BM25: questions with a specific term ("How does pre-market trading work?"). The hybrid
recovers many of both ("How do you determine the dividend payout date for Mutual Funds?": BM25 rank 3, Dense
rank 7, hybrid rank 1). [Ch. 7.9]

**53. What about the questions no model answers?**
159 questions have no relevant passage in any model's top 10 (174 with the original settings); 63 have none in any
top 100. Causes: unjudged good answers, answers beyond the 256-word-piece limit, short ambiguous questions.

**54. If you had one more week?**
A cross-encoder reranker on the fused top candidates (Recall@100 is 0.72 but nDCG@10 only 0.40, so good passages
are retrieved but ranked too low), then fine-tuning the encoder on the training split.

**55. What are the limitations?**
One dataset; a general encoder not adapted to finance; 256-word-piece truncation; tuning on 500 dev questions; a
stopword list that removes "not" and "interest"; incomplete judgments; latency on one laptop.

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
Invisible text on dark-mode laptops (CSS for dark mode on a forced light background, fixed with a single explicit
light theme), and old results staying under a newly typed question (the question box was in a form, fixed with
live search and results labelled with their question).

**60. How do you make sure the code is correct?**
An offline test suite (about 130 tests): hand-calculated metrics and fusion, BM25 equivalence with rank_bm25, the
retriever contract for all models, explanations that add up to the scores, cache invalidation, no label leakage,
report handling, HTML escaping, and the real Streamlit pages including the Presentation page. [Ch. 10]

**61. How would someone reproduce your numbers?**
Clone, install from the lock file, run the five commands in Chapter 9 §9.3; or unpack the artifact bundle. Every
report records data hashes, settings and environment.

**62. Can it be deployed?**
Yes, as a Docker container on Hugging Face Spaces (free tier: 2 vCPU, 16 GB). It uses 1.15 GB of memory there and
reuses the shipped embedding cache. [DEPLOYMENT.md]

## H. Tricky questions

**63. Isn't comparing to a non-fine-tuned dense model unfair to BM25?**
Neither is trained on FiQA: MiniLM uses its published weights, and BM25 only had five numbers and a preprocessing
option chosen on dev. Both are close to BEIR's zero-shot setting.

**64. Couldn't the hybrid's gain come from tuning α on data similar to test?**
alpha was chosen on dev, a separate set of questions. The gain over Dense is similar on dev (+0.039) and test
(+0.032), which suggests it is not overfitting.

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

**69. A result shows "0/3 query terms". How was it retrieved?**
Lexical models only return passages that share a query term. Dense and the hybrids can return passages with no
shared term at all, because they match meaning; that is visible as "0/3 query terms".

**70. Why not use an approximate nearest-neighbour index?**
At 57,638 passages exact search takes 17 ms and gives exact results; ANN trades accuracy for speed and only pays off
at much larger scales.

## I. Added for the presentation branch

**71. How do you know the faster BM25 gives the same results?**
We compared the full score vector (all 57,638 passages) of both engines for every dev and test question:
1,148 of 1,148 bit-identical, all top-100 rankings identical. Tests repeat this on random corpora and settings.

**72. What is Holm correction?**
With ten comparisons, some would look significant by chance. Holm sorts the p-values and multiplies the smallest
by 10, the next by 9, and so on (never decreasing). It controls the chance of any false positive like Bonferroni
but is less strict.

**73. What is a bootstrap confidence interval?**
Resample the 648 test questions with replacement 10,000 times and recompute the mean each time; the middle 95%
of those means is the interval. It shows how much the score could vary with a different sample of questions.

**74. Why change only one thing at a time instead of a full grid?**
Preprocessing changes the vocabulary that k1 and b act on, and fusion depends on the BM25 ranking, so we tuned in
that order. A full product of all options would be expensive and more likely to overfit 500 dev questions. As a
check we repeated the preprocessing ablation at the tuned k1 and b and got the same winner.

**75. Can the score explanations be trusted?**
They are computed from the same objects that ranked the passage, and tests check that the parts add up to the
displayed score (exactly for BM25 and fusion, within float32 rounding for TF-IDF).

**76. Is the presentation using live results?**
The presentation sections read saved results. The demo buttons open the live Search and Compare pages, which run
the models; we verified that the live rankings for the demo questions equal the saved ones.
