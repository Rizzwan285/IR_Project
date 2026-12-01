# 5. Retrieval models in depth

Five models, one contract: `retrieve(query, k) → [(passage_id, score), …]`, best first, ties broken by
ascending passage ID. This chapter explains, for each model, the intuition, the exact formula as implemented,
what happens in the code, its cost, and where it fails — using real numbers from FiQA.

| Model | Family | Code | Library doing the heavy lifting |
|---|---|---|---|
| TF-IDF | Lexical, vector space | `src/base_models/tfidf.py` | scikit-learn `TfidfVectorizer` |
| BM25 | Lexical, probabilistic | `src/base_models/bm25.py` | `rank_bm25.BM25Okapi` |
| Dense | Semantic, neural | `src/base_models/dense.py` | `sentence-transformers` + NumPy |
| Hybrid RRF | Fusion of ranks | `src/base_models/hybrid.py` | own code |
| Hybrid Weighted | Fusion of scores | `src/base_models/hybrid.py` | own code |

---

## 5.1 TF-IDF with cosine similarity

### Formula (as implemented by scikit-learn with our settings)

- Term frequency: raw count tf<sub>t,d</sub> (`sublinear_tf=False`).
- Smoothed IDF: idf<sub>t</sub> = ln((1 + N) / (1 + df<sub>t</sub>)) + 1, with N = 57,638.
- Weight: w<sub>t,d</sub> = tf<sub>t,d</sub> × idf<sub>t</sub>, then each passage vector is divided by its
  Euclidean length (L2 norm).
- The query goes through the same transformation; score = dot product = cosine similarity.

### What the code does

1. **Indexing (once, ~3 s):** tokenize all passages with `TextPreprocessor`, fit the vectorizer, store a
   57,638 × 80,426 **sparse** float32 matrix (only non-zero entries are stored).
2. **Query (~15 ms):** transform the question into a sparse vector. If it contains no known word, return no
   results. Otherwise compute `doc_matrix @ query_vector` (one score per passage), then `top_k`.

### Real example: "What is Sensex?"

Query weights after normalisation: *sensex* 0.969 (idf 10.35), *what* 0.216 (idf 2.30), *is* 0.122
(idf 1.30).

| Rank | Passage | Shared words → contributions | Score |
|---:|---|---|---:|
| 1 | #137184 (124 tokens) | sensex 0.196 + what 0.019 + is 0.006 | 0.221 |
| 2 | #79270 (56 tokens) | sensex 0.205 + is 0.006 | 0.211 |
| 3 | #310032 (346 tokens) | sensex 0.104 + what 0.015 + is 0.007 | 0.126 |
| 4 | #261825 "So: What you do:" (4 tokens) | what 0.121 | 0.121 |
| 5 | #550450 (61 tokens) | what 0.070 + is 0.040 | 0.110 |

Only 4 passages in the corpus contain *sensex*; three of them take ranks 1–3. After that only *what* and *is*
remain, and the 4-token passage wins because, after normalisation, *what* is a quarter of it.

### Strengths and weaknesses

- ✅ Fastest model here (14.5 ms per query), transparent, no training, no GPU.
- ❌ Linear term frequency, length bias from cosine normalisation, stopwords still count, no synonyms.
- Test result: nDCG@10 **0.164** — the weakest model.

---

## 5.2 Okapi BM25

### Formula (rank_bm25's `BM25Okapi`)

$$\mathrm{score}(q,d)=\sum_{t\in q}\mathrm{IDF}(t)\cdot\frac{f(t,d)\,(k_1+1)}{f(t,d)+k_1\left(1-b+b\,\frac{|d|}{\mathrm{avgdl}}\right)}$$

$$\mathrm{IDF}(t)=\ln\frac{N-n(t)+0.5}{n(t)+0.5},\quad\text{replaced by }\varepsilon\cdot\overline{\mathrm{IDF}}\text{ when negative}$$

With k<sub>1</sub> = 1.5, b = 0.75, ε = 0.25, avgdl = 138.48, mean IDF = 9.595 → the floor is
0.25 × 9.595 = **2.399**.

Note the sum runs over query tokens *with repetition*: a query that says "tax tax" counts *tax* twice.

### The three ideas in the formula

| Idea | Where in the formula | Effect |
|---|---|---|
| Rare words matter more | IDF(t) | *sensex* (4 passages) → 9.46; *what* → 0.99 |
| Repetition helps, with diminishing returns | f(k<sub>1</sub>+1)/(f + k<sub>1</sub>·…) | tf 1→1.0, 2→1.43, 4→1.82, 8→2.11 (average length), never above 2.5 |
| Long passages are penalised | b·\|d\|/avgdl in the denominator | the same match counts less in a long passage |

### Real example: "What is Sensex?"

| Rank | Passage | Length | Contributions | Score |
|---:|---|---:|---|---:|
| 1 | #79270 | 56 | sensex 12.92 + is 4.24 | 17.16 |
| 2 | #137184 | 124 | sensex 9.93 + is 3.55 + what 1.46 | 14.93 |
| 3 | #310032 | 346 | sensex 5.65 + is 3.34 + what 1.20 | 10.18 |

Compare with TF-IDF: the short passage #79270 moves to first, and "So: What you do:" drops out of the top 100
entirely, because its only shared word (*what*) has a tiny IDF and BM25's saturation stops one occurrence from
dominating.

**The ε floor quirk:** *is* occurs in more than half of all passages, so its raw IDF is negative and is
replaced by 2.399 — making it weigh *more* than *what* (0.986). This is how `rank_bm25` works; Lucene/
Elasticsearch use a different IDF (`ln(1 + (N − n + 0.5)/(n + 0.5))`, always positive), so our BM25 numbers are
not directly comparable with Lucene BM25 numbers in papers.

### Cost

- Indexing ~3 s (tokenize every passage, count terms).
- Query **~216 ms** — the slowest single model. `rank_bm25.get_scores` loops in Python over all 57,638 passages
  for each query term. That is a property of this library, not of BM25: an inverted-index engine
  (Lucene, Pyserini) would only touch passages containing the query terms and take about a millisecond.

### Strengths and weaknesses

- ✅ The classic strong lexical baseline; excellent on rare exact terms (tickers, product names, form numbers).
- ❌ Still purely lexical: *home loan* never matches *mortgage*.
- Test result: nDCG@10 **0.217** (+32% over TF-IDF, p < 0.001).

---

## 5.3 Dense retrieval (bi-encoder)

### The model

**sentence-transformers/all-MiniLM-L6-v2**, pinned to revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`:

- A 6-layer MiniLM transformer (a compressed BERT-style model). Its output token vectors are mean-pooled into
  one **384-dimensional** sentence vector.
- Pretrained by the sentence-transformers project with a contrastive objective on about a billion sentence
  pairs, so that a question and its answer (or two paraphrases) end up close together.
- Maximum input: **256 word-pieces**; longer text is truncated.
- We do **not** fine-tune it on FiQA.

### Formula

$$\vec q = \frac{f_\theta(q)}{\lVert f_\theta(q)\rVert},\quad \vec d = \frac{f_\theta(d)}{\lVert f_\theta(d)\rVert},\qquad
\mathrm{score}(q,d) = \vec q\cdot\vec d = \cos\big(f_\theta(q), f_\theta(d)\big)$$

### What the code does

1. **Indexing (once):** encode all 57,638 passages in batches of 64 → normalise → a 57,638 × 384 float32
   matrix (84 MB). This took **41 minutes** on the project laptop's CPU (901 batches, ~2.8 s each), and is
   saved in the content-addressed cache (Chapter 4 §4.5). Every later start loads it in about 4.5 s.
2. **Query (~17 ms in total):** encode the question with the transformer (most of the time), normalise, one matrix-vector product
   (57,638 × 384), `top_k`. This is **exact search**: every passage is scored. No approximate index (FAISS,
   HNSW) is needed at this size.

### Real example: "Is it smart to clear my home loan early?"

| Rank | Passage | Cosine | Beginning of the passage |
|---:|---|---:|---|
| 1 | #188672 | 0.629 | "Many mortgages penalize early payment…" |
| 2 | #243065 | 0.603 | "This is a very complicated thing to try to do. … a huge penalty for paying off a loan early" |
| 3 | #420441 | 0.586 | "Disclosure: I work for Wells Fargo Home Mortgage…" |

And cos("home loan", "mortgage") = 0.719 versus cos("home loan", "dividend") = 0.136. BM25's #2 for the same
question is an Amazon voice-assistant passage ("…controlling my **smart home**…").

### Strengths and weaknesses

- ✅ Bridges the vocabulary gap; best single model; fast queries once the corpus is encoded.
- ❌ Rare terms are split into generic pieces by the model's tokenizer — *Sensex* becomes *sense* + *##x*, so the
  model sees something close to the ordinary word "sense", while BM25 treats *sensex* as one very rare, very
  informative token (IDF 9.46).
- ❌ One-off encoding cost; truncation at 256 word-pieces (6,864 passages are longer than 256 tokens); exact
  rare terms can be blurred (e.g. question #10601 "Bitcoin Cost Basis Purchases": BM25 puts the answer at #1,
  Dense only at #14).
- Test result: nDCG@10 **0.369** (+70% over BM25, p < 0.001).

---

## 5.4 Hybrid retrieval: common machinery

Both hybrids follow the same three steps (`HybridRetriever` in `hybrid.py`):

1. **Candidate generation.** BM25 and Dense each return their top **100** (`fusion_candidate_k`).
2. **Filtering.** BM25 hits with score ≤ 0 are dropped: they share no weighted term with the question, so
   their order among themselves would be an arbitrary ID tie-break, not evidence.
3. **Fusion** with `fuse(method, lexical_hits, semantic_hits, alpha=…, rrf_k=…)`, then sort by fused score
   (ties → ascending ID) and keep the top *k*.

Up to 200 distinct passages can be candidates (fewer when the lists overlap). A passage that neither
component puts in its top 100 can never be returned by a hybrid.

**Same code online and offline.** The tuning script calls exactly the same `fuse()` function on saved rankings.
We verified that re-fusing the saved test rankings offline reproduces both live hybrids' rankings for all 648
test questions (0 mismatches).

**Cost.** A hybrid runs both components: ≈ 216 ms (BM25) + 17 ms (Dense) + fusion ≈ **236 ms** per query.

---

## 5.5 Hybrid RRF (Reciprocal Rank Fusion)

$$\mathrm{RRF}(d) = \sum_{r\in\{\mathrm{BM25},\,\mathrm{Dense}\}} \frac{1}{k + \mathrm{rank}_r(d)},\qquad k = 5$$

A passage missing from a list gets nothing from that list.

**Example with k = 5:** a passage at BM25 #3 and Dense #1 scores 1/(5+3) + 1/(5+1) = 0.125 + 0.167 = **0.292**.
A passage at Dense #1 only scores 0.167; at BM25 #1 only, also 0.167 — **both lists carry the same weight**.

**Why k = 5 and not the textbook 60?** Cormack et al. (2009) proposed k = 60, which flattens differences
between ranks. We swept k ∈ {1, 5, 10, 20, 30, 40, 60, 80, 100, 150, 200} on the dev split; small k was best
(dev nDCG@10: k=5 → 0.3760, k=60 → 0.3367). Small k lets the top ranks dominate, which matters when one list
(Dense) is much better at the very top.

**Why RRF still does not beat Dense:** even at its best, RRF on dev (0.376) stays below Dense alone (0.388).
On test it scores 0.359 vs Dense 0.369, a difference that is **not statistically significant** (p = 0.19). The
equal vote is the problem: BM25 is much weaker on FiQA (0.22 vs 0.37), so its mistakes get as much say as
Dense's good results.

---

## 5.6 Hybrid Weighted (normalised score fusion) — the best model

### Formula

For each question, separately for each candidate list:

$$\hat s(d) = \frac{s(d) - \min_{\text{list}} s}{\max_{\text{list}} s - \min_{\text{list}} s}\quad(\text{all-equal list} \to 1)$$

$$\mathrm{score}(d) = \alpha\,\hat s_{\mathrm{BM25}}(d) + (1-\alpha)\,\hat s_{\mathrm{Dense}}(d),\qquad \alpha = 0.3$$

A passage missing from a list contributes 0 from it. The best passage of each list therefore contributes
exactly α (BM25) or 1 − α (Dense); the fused score lies in [0, 1].

### Why normalise?

BM25 scores here range over tens (17.16 for the Sensex example) and depend on the question; cosines lie in
[−1, 1]. Adding raw scores would let BM25 dominate completely. Min-max maps each list to [0, 1] per question,
so α really controls the share of influence.

### Real example from the app

*"Should I pay off my mortgage early or invest the money?"*, top result **#473865**, fused score **0.9516**:

| Component | Rank in its candidate list | Normalised score | × weight | Contribution |
|---|---:|---:|---:|---:|
| BM25 | #3 | 0.84 | × 0.3 | 0.252 |
| Dense | #1 | 1.00 | × 0.7 | 0.700 |
| **Total** | | | | **0.952** |

The app shows exactly these chips under every hybrid result ("BM25 #3 → 0.252 · Dense #1 → 0.700"), computed
by `HybridRetriever.explain()`. A test checks that the two contributions always add up to the fused score.

### Why α = 0.3

Swept α = 0, 0.05, …, 1.0 on the dev split (500 questions). Dev nDCG@10 rises from 0.388 (α = 0, pure Dense)
to a peak of **0.411 at α = 0.3**, then falls steeply to 0.228 at α = 1 (pure BM25). A small lexical share
helps; a large one hurts. α was frozen in `config.py` before the test split was evaluated.

### Result

Test nDCG@10 **0.395** — best of all five models, best on every metric at k = 10, best nDCG at every cutoff,
+7.1% over Dense (p < 0.001). It wins on 150 questions, loses on 110 and ties on 388 against Dense. Dense keeps a
marginally higher Recall@100 (0.706 vs 0.703): the hybrid mainly *re-orders the top* rather than finding many
new passages.

---

## 5.7 Side-by-side summary

| | TF-IDF | BM25 | Dense | Hybrid RRF | Hybrid Weighted |
|---|---|---|---|---|---|
| Representation | sparse TF-IDF vector | term counts + IDF | 384-d embedding | two ranked lists | two scored lists |
| Score | cosine | BM25 sum | cosine | Σ 1/(5 + rank) | 0.3·BM25̂ + 0.7·Densê |
| Tuned parameters | none | none (library defaults) | none (pretrained) | k = 5 (dev) | α = 0.3 (dev) |
| Index build | ~3 s | ~3 s | 41 min once, then ~4.5 s from cache | (components) | (components) |
| Query latency | 14.5 ms | 216 ms | 17 ms | 235 ms | 236 ms |
| Test nDCG@10 | 0.164 | 0.217 | 0.369 | 0.359 | **0.395** |
