# 5. Retrieval models in depth

Five models, one contract: `retrieve(query, k) -> [(passage_id, score), ...]`, best first, ties broken by
ascending passage ID. For each model this chapter answers the same eleven questions: what it is, why we use it,
how it works, what gives a high score, the formula, a small worked example, its parameters, how they were
chosen, what we found, strengths and limitations, and where the code is. Worked examples use the final
configuration and real FiQA passages, and match the "Why this result?" panel in the app.

| Model | Family | Code | Heavy lifting |
|---|---|---|---|
| TF-IDF | lexical, vector space | `src/base_models/tfidf.py` | scikit-learn `TfidfVectorizer` |
| BM25 | lexical, probabilistic | `src/base_models/bm25.py` | own inverted index, `rank_bm25` formula |
| Dense | semantic, neural | `src/base_models/dense.py` | `sentence-transformers` + NumPy |
| Hybrid RRF | fusion of ranks | `src/base_models/hybrid.py` | own code |
| Hybrid Weighted | fusion of scores | `src/base_models/hybrid.py` | own code |

TF-IDF and BM25 share one preprocessing: lowercase, word tokens (`\b\w+\b`), scikit-learn stopwords removed,
Porter stemming. It was chosen on dev (Chapter 7.3). Dense reads the raw text.

---

## 5.1 TF-IDF with cosine similarity

1. **What it is.** The vector space model: each text is a sparse vector with one weight per vocabulary term.
2. **Why we use it.** The classic baseline; transparent, fast, and the starting point for BM25.
3. **How it works.** Fit the vocabulary and IDF on the corpus once, store a sparse passage x term matrix. A
   question becomes a vector the same way; every passage is scored by cosine similarity.
4. **High score.** Sharing several rare (high-IDF) terms with the question, especially in a short passage.
5. **Formula** (scikit-learn defaults: raw tf, smoothed IDF, L2 normalization):

   $$w_{t,d}=\mathrm{tf}_{t,d}\cdot\Big(\ln\frac{1+N}{1+\mathrm{df}_t}+1\Big),\qquad
   \mathrm{score}(q,d)=\frac{\vec q\cdot\vec d}{\lVert\vec q\rVert\,\lVert\vec d\rVert}$$

   Because both vectors have unit length, the score is the sum over shared terms of (query weight x passage
   weight).
6. **Worked example.**

   Question: *What is Sensex?* After stopword removal and stemming the only query term is **sensex**, which
   appears in just 4 of 57,638 passages, so its IDF is ln(57,639 / 5) + 1 = **10.35**. The query vector has a
   single non-zero entry, so each passage's score is the normalized weight of *sensex* in that passage:

   | Rank | Passage | tf of *sensex* | Score |
   |---:|---|---:|---:|
   | 1 | 137184 | 1 | 0.245 |
   | 2 | 79270 | 1 | 0.223 |
   | 3 | 310032 | 1 | 0.136 |

   All three contain the word once, so the order depends only on each passage's vector length: a passage with
   many other high-IDF words (79270 is full of index numbers) has a longer vector, and the *sensex* weight is a
   smaller share of it. With the original settings *what* and *is* also counted, and a 4-token passage,
   "So: What you do:", ranked 4th; stopword removal removes that kind of match.

7. **Parameters.** Smoothed IDF, raw tf, L2 normalization, float32.
8. **How chosen.** Library defaults (not tuned). Preprocessing was chosen on dev; TF-IDF on its own would have
   preferred stemming without stopwords (0.2046 vs 0.2012 dev nDCG@10), a small difference we accepted to keep
   one shared configuration.
9. **Findings.** Test nDCG@10 0.173 (original settings 0.164), the weakest model. Query latency about 8 ms.
10. **Strengths / limitations.** Simple, fast, explainable. Repetition is unbounded, cosine normalization
    favours very short passages, and synonyms never match.
11. **Code.** `TfidfRetriever` in `src/base_models/tfidf.py` (`explain_document` gives the term table).

---

## 5.2 Okapi BM25

1. **What it is.** The standard probabilistic keyword model (Robertson and colleagues, Okapi system).
2. **Why we use it.** The strongest classic lexical baseline and the lexical half of both hybrids.
3. **How it works.** For each query term, add IDF x a term-frequency factor that saturates with repetition
   (k1) and is normalized by passage length (b). Our implementation keeps an inverted index: for every term the
   list of passages that contain it, with counts. A query only touches those lists.
4. **High score.** Containing the question's rare terms, a few times, in a passage that is not unusually long.
5. **Formula** (the variant of `rank_bm25.BM25Okapi`):

   $$\mathrm{score}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\cdot\frac{f(t,d)\,(k_1+1)}{f(t,d)+k_1\left(1-b+b\,\frac{|d|}{\mathrm{avgdl}}\right)},
   \qquad \mathrm{IDF}(t)=\ln\frac{N-n(t)+0.5}{n(t)+0.5}$$

   A word in more than half the passages would get a negative IDF; `rank_bm25` replaces it with
   epsilon x (average IDF), epsilon = 0.25. A repeated query word is counted again. With k1 = 1.0 and an
   average-length passage, the term factor for tf = 1, 2, 4, 8 is 1.0, 1.33, 1.6, 1.78, never more than 2.
6. **Worked example.**

   Same question, *What is Sensex?* (avgdl = 66.2 terms after preprocessing, IDF(*sensex*) =
   ln((57,638 - 4 + 0.5) / 4.5) = **9.46**). Each passage contains *sensex* once, so only the length term differs:

   | Rank | Passage | Length | Term factor 2 / (1 + 1.0 x (0.5 + 0.5 x len / 66.2)) | Score = 9.46 x factor |
   |---:|---|---:|---:|---:|
   | 1 | 79270 | 39 | 1.114 | 10.54 |
   | 2 | 137184 | 57 | 1.036 | 9.80 |
   | 3 | 310032 | 162 | 0.734 | 6.94 |

   Shorter passages win, but with b = 0.5 a passage 2.5 times the average length still keeps 73% of the
   weight. Unlike TF-IDF, BM25 puts 79270, the passage that actually explains the index, first.

   Saturation shows on a longer question, *How do you determine the dividend payout date for Mutual Funds?*
   (terms *determin, dividend, payout, date, mutual, fund*). BM25's top passage, 39407 (54 terms), scores 24.20:

   | Term | tf | IDF | Contribution |
   |---|---:|---:|---:|
   | dividend | 3 | 3.56 | 5.47 |
   | payout | 1 | 5.50 | 5.77 |
   | date | 1 | 3.66 | 3.84 |
   | mutual | 2 | 3.89 | 5.35 |
   | fund | 5 | 2.23 | 3.77 |

   *fund* occurs five times but adds only 1.69 x its IDF; the rare *payout* adds more from a single
   occurrence. This is the table the app's "Why this result?" panel shows.

7. **Parameters.** k1 = 1.0, b = 0.5, epsilon = 0.25.
8. **How chosen.** k1 and b by a 30-point grid on dev (original: library defaults 1.5 and 0.75, which scored
   only 0.003 lower). epsilon is the library default.
9. **Findings.** Test nDCG@10 0.249 (original 0.217); the gain came mostly from stemming. Scoring is about
   2 ms per question with the inverted index, versus about 106 ms with `rank_bm25`, with bit-identical scores.
10. **Strengths / limitations.** Excellent on rare exact terms (tickers, form numbers, jargon) and fully
    explainable. Still keyword matching: "home loan" never matches "mortgage". Our IDF differs from Lucene's,
    so absolute numbers are not comparable with Lucene-based papers.
11. **Code.** `InvertedBM25` and `BM25Retriever` in `src/base_models/bm25.py`; `engine="rank_bm25"` keeps the
    original library path; `tests/test_bm25_engine.py` checks the equivalence.

---

## 5.3 Dense retrieval (bi-encoder)

1. **What it is.** A pretrained neural sentence encoder, **all-MiniLM-L6-v2** (pinned revision
   `c9745ed1...`): a 6-layer MiniLM transformer whose token vectors are mean-pooled into one 384-number vector.
2. **Why we use it.** It matches meaning rather than exact words, which addresses FiQA's vocabulary mismatch.
3. **How it works.** Encode all 57,638 passages once (41 minutes on the laptop CPU), normalize, cache on disk.
   At query time encode the question and take one matrix-vector product: exact cosine with every passage.
4. **High score.** Expressing the same idea as the question, in any wording.
5. **Formula.**

   $$\vec q=\frac{f(q)}{\lVert f(q)\rVert},\quad \vec d=\frac{f(d)}{\lVert f(d)\rVert},\qquad \mathrm{score}(q,d)=\vec q\cdot\vec d$$

6. **Worked example.** Query *How can I purchase a home?* (cosines computed with the real model,
   `outputs/presentation/illustrations.json`): "A mortgage can help someone buy a house." 0.56 (no shared index
   term); "You can purchase a home warranty to cover appliance repairs." 0.30 (shares *purchas*, *home*); "Index
   funds are a cheap way to invest for retirement." 0.18. Dense prefers the paraphrase; a keyword model would
   prefer the warranty sentence. On the real test question *Where does the money go when I buy stocks?* Dense
   puts the judged answer ("The money goes to the seller...") at rank 1, while BM25 has no relevant passage in
   its top 100.
7. **Parameters.** Model and revision, 384 dimensions, 256 word-piece input limit, batch size 64, device CPU.
8. **How chosen.** Model: engineering choice (small, CPU-friendly, widely used, no training needed). Dimensions
   and input limit: fixed by the pretrained model. Batch size: engineering choice that affects speed only.
   Nothing is tuned or trained on FiQA.
9. **Findings.** Test nDCG@10 0.369, the best single model, and far ahead on questions whose answers use other
   words (0.27 vs BM25 0.10 on low keyword overlap questions). Unchanged from the original run because nothing
   about it changed.
10. **Strengths / limitations.** Handles paraphrase and synonyms; fast once the corpus is encoded. Weaker on rare
    exact terms (on "How does pre-market trading work?" it has no relevant passage in its top 100); long passages
    are truncated; scores cannot be explained word by word.
11. **Code.** `DenseRetriever` in `src/base_models/dense.py`; the content-addressed cache is described in
    Chapter 4.5.

---

## 5.4 Hybrid retrieval: shared machinery

Both hybrids (`HybridRetriever` in `hybrid.py`):

1. **Candidates.** BM25 and Dense each return their top **200** (`fusion_candidate_k`, chosen on dev from 20,
   50, 100 and 200). BM25 hits with score 0 share no query term and are not candidates.
2. **Fusion** with `fuse(method, lexical_hits, semantic_hits, alpha=..., rrf_k=...)`, sorted by fused score
   (ties by ascending ID), top k returned.

A passage outside both candidate lists can never be returned. The tuning code calls the same `fuse()` on saved
rankings, so the dev numbers describe exactly what the app does. Latency is roughly BM25 + Dense + a small
fusion cost.

## 5.5 Hybrid RRF (Reciprocal Rank Fusion)

1. **What it is.** Rank fusion (Cormack, Clarke and Buettcher, 2009).
2. **Why we use it.** It combines two rankings without caring about their score scales.
3. **How it works.** Each list gives a passage 1/(k + rank); the contributions are added.
4. **High score.** Being near the top of both lists.
5. **Formula.** $\mathrm{RRF}(d)=\sum_{r\in\{\mathrm{BM25},\mathrm{Dense}\}}\frac{1}{k+\mathrm{rank}_r(d)}$, k = 5.
6. **Worked example.** At BM25 rank 3 and Dense rank 1: 1/8 + 1/6 = 0.292. At Dense rank 1 only: 0.167. At
   BM25 rank 1 only: also 0.167. Both lists carry the same weight. Real case in 5.6.
7. **Parameters.** k = 5; 200 candidates per list.
8. **How chosen.** k swept over 1, 5, 10, 20, 30, 40, 60, 80, 100, 150, 200 on dev; 5 was best (0.4015; the
   common default 60 gives 0.3782). A small k lets the top ranks dominate.
9. **Findings.** Test nDCG@10 0.380 (original 0.359). Now slightly above Dense, but not significantly
   (p = 0.114). It improved because BM25 improved: an equal vote hurts less when the weaker list is better.
10. **Strengths / limitations.** No score normalization or weight to tune beyond k. Gives both lists an equal
    say even when one is much weaker.
11. **Code.** `rrf_scores` and `fuse` in `hybrid.py`.

## 5.6 Hybrid Weighted (normalized score fusion), the best model

1. **What it is.** A convex combination of the two models' normalized scores.
2. **Why we use it.** It lets a weaker but complementary signal (BM25) contribute in proportion.
3. **How it works.** For each question, min-max normalize each candidate list to [0, 1], then mix with weight
   alpha. A passage missing from a list gets 0 from it.
4. **High score.** A top Dense score plus solid keyword evidence.
5. **Formula.**

   $$\hat s(d)=\frac{s(d)-\min s}{\max s-\min s}\ (\text{constant list}\to 1),\qquad
   \mathrm{score}(d)=\alpha\,\hat s_{\mathrm{BM25}}(d)+(1-\alpha)\,\hat s_{\mathrm{Dense}}(d),\quad \alpha=0.4$$

   Raw BM25 scores are unbounded (often 10 to 40) while cosines lie in [-1, 1]; without normalization BM25 would
   dominate the sum.
6. **Worked example.**

   Question: *How do you determine the dividend payout date for Mutual Funds?* (test question #2724, the
   "fusion wins" demo). Passage 491472 is judged relevant. BM25 ranks it 3rd and Dense 7th, and neither top-10
   alone scores well (BM25 nDCG@10 0.31, Dense 0.20). Normalization uses the minimum and maximum of each
   200-deep candidate list:

   | | BM25 | Dense |
   |---|---:|---:|
   | Rank in its own list | 3 | 7 |
   | Raw score | 21.67 | 0.586 |
   | List minimum / maximum | 10.85 / 24.20 | 0.422 / 0.662 |
   | Normalized | (21.67 - 10.85) / (24.20 - 10.85) = 0.810 | (0.586 - 0.422) / (0.662 - 0.422) = 0.681 |
   | Weight | 0.4 | 0.6 |
   | Contribution | 0.324 | 0.409 |

   Fused score 0.324 + 0.409 = **0.733**, rank 1. Runner-up 162916 scores 0.709 (BM25 #2, but Dense #20). Dense's
   own first passage, 338909, gets only 0.600: it is not in BM25's top 200, so its BM25 part is 0. RRF (k = 5)
   also puts 491472 first: 1/(5 + 3) + 1/(5 + 7) = 0.125 + 0.083 = 0.208. The hybrids reach nDCG@10 0.82
   (Weighted) and 0.80 (RRF) on this question.

7. **Parameters.** alpha = 0.4; 200 candidates per list.
8. **How chosen.** alpha in 0, 0.05, ..., 1 on dev at each candidate depth; best 0.4 at depth 200 (dev 0.4272).
   alpha = 0 is Dense alone (0.3881), alpha = 1 is BM25 alone (0.2682).
9. **Findings.** Test nDCG@10 **0.401**, best of the five on every metric at k = 10 and in Recall@100;
   +0.032 over Dense, Holm p = 0.001, better on 193 questions, worse on 133. It can hurt when Dense is very
   wrong and BM25 right, or the reverse (61 test questions lose 0.2 or more against the better component).
10. **Strengths / limitations.** Tunable balance; best results here. Needs dev data to tune alpha; min-max
    depends on the extreme scores of each list (a deeper list changes the minimum).
11. **Code.** `min_max`, `weighted_scores`, `fuse` and `HybridRetriever.explain` in `hybrid.py`.

---

## 5.7 Side-by-side summary

| | TF-IDF | BM25 | Dense | Hybrid RRF | Hybrid Weighted |
|---|---|---|---|---|---|
| Representation | sparse TF-IDF vector | inverted index (tf, df, lengths) | 384-d embedding | two ranked lists | two scored lists |
| Score | cosine | BM25 sum | cosine | sum of 1/(5 + rank) | 0.4 BM25 + 0.6 Dense (normalized) |
| Settings | library defaults | k1 = 1.0, b = 0.5 (dev) | pretrained, not tuned | k = 5, 200 candidates (dev) | alpha = 0.4, 200 candidates (dev) |
| Index build | seconds | seconds | 41 min once, then cached | (components) | (components) |
| Test nDCG@10 | 0.173 | 0.249 | 0.369 | 0.380 | **0.401** |

Latency figures are in Chapter 7.8.
