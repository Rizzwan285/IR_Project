# 2. Information Retrieval fundamentals

This chapter builds the theory from zero, using the project's own data for every example. If you understand
this chapter, you can explain every design choice in FinSearch.

The worked examples here were computed with the **original** settings (lowercase word tokens, no stopword removal
or stemming, BM25 k1 = 1.5, b = 0.75), because they keep every word visible. The final configuration also
removes stopwords and stems words, and uses k1 = 1.0, b = 0.5 (Chapter 7). The "Why this result?" panel in the
app's Search page shows the same kind of breakdown for the final configuration.

## 2.1 The vocabulary of IR

| Term | Meaning in FinSearch |
|---|---|
| **Document / passage** | One answer from the FiQA collection, identified by an ID such as `188672`. FiQA calls them documents; we call them passages because they are short answer texts. |
| **Corpus / collection** | All 57,638 passages. Every model searches the same corpus. |
| **Query** | A user's question, e.g. *"What is Sensex?"* |
| **Relevance** | Whether a passage actually answers the query. In FiQA it is **binary**: 1 (relevant) or not. |
| **Relevance judgments (qrels)** | The answer key: for each benchmark question, the list of passages humans marked relevant. Short for "query relevance judgments". |
| **Retriever / model** | A function `retrieve(query, k)` that returns the top-*k* `(passage_id, score)` pairs, best first. |
| **Score** | A number a model assigns to a (query, passage) pair. Higher = more relevant *according to that model*. Scores from different models are on different scales and cannot be compared. |
| **Ranking / ranked list** | The passages sorted by score. Users read from the top, so the top positions matter most. |
| **Top-k / cutoff** | The first *k* results. We evaluate at k = 1, 3, 5, 10, 20, 100; k = 10 ("the first page") is the headline. |

A retrieval system never "knows" what is relevant; it guesses with a scoring function. Evaluation compares
those guesses with the human answer key.

## 2.2 From text to tokens

Before any lexical model can compare texts, it must cut them into **tokens** (roughly, words). FinSearch's
tokenizer is deliberately simple (`src/preprocessing.py`):

1. **Lowercase** everything: `Sensex` → `sensex`.
2. **Extract word characters** with the regular expression `\b\w+\b`: runs of letters, digits and underscore.
   Punctuation separates tokens.

```
"Is it smart to clear my home loan early?"
→ ['is', 'it', 'smart', 'to', 'clear', 'my', 'home', 'loan', 'early']

"What's the 401k rule?"
→ ['what', 's', 'the', '401k', 'rule']
```

What the tokenizer does **not** do by default (all available as options in `config.py`, all off):

| Option | Example | Why it is off by default |
|---|---|---|
| Stopword removal | drop *is, it, to, the* | BM25's IDF already gives common words little weight; keeping the defaults makes the baselines standard |
| Stemming (Porter) | *investing → invest* | Changes the vocabulary; a separate experiment |
| Lemmatization (WordNet) | *mortgages → mortgage* | Needs an extra download; a separate experiment |

The same tokenizer is used for TF-IDF, BM25 and the dataset statistics, so they agree. The Dense model does
not use it at all: it receives the raw text, because a neural encoder has its own sub-word tokenizer and
benefits from natural language (word order, punctuation, stopwords all carry meaning for it).

The **vocabulary** is the set of distinct tokens in the corpus: **80,426** for FiQA.

## 2.3 The inverted index and why lexical search is fast

A lexical model only needs to know, for each word, *which passages contain it and how often*. This is an
**inverted index**: a map from each term to its **postings list** of (passage, count) pairs.

Real postings from the FiQA corpus (passage ID, number of occurrences):

```
mortgage → [(100039, 3), (100136, 4), (100280, 2), …, (188672, 1), …, (402950, 6), …, (473865, 7), …]   2,283 passages
sensex   → [(137184, 1), (144261, 1), (310032, 1), (79270, 1)]                                           only 4 passages
```

A query only touches the postings of its own words, so most passages are never examined. In FinSearch, the
TF-IDF "index" is a sparse matrix (passages × vocabulary) that plays the same role. BM25 uses a real inverted
index (`InvertedBM25` in `src/base_models/bm25.py`): for each query term it adds a contribution only for the
passages in that term's postings list. The original version used the `rank_bm25` library, which keeps
per-passage term counts and checks every passage for every query term; the inverted index gives identical scores
about 46 times faster (about 2 ms instead of about 106 ms per question).

## 2.4 The vector space model and TF-IDF

**Idea:** represent every text as a vector with one dimension per vocabulary word, then measure how much two
vectors point in the same direction.

What should the value in each dimension be? Two intuitions:

- **Term frequency (TF):** a word that appears several times in a passage is probably important to it.
- **Inverse document frequency (IDF):** a word that appears in almost every passage (*the*, *is*) says nothing
  about any particular passage; a rare word (*Sensex*) is very informative.

TF-IDF multiplies them:

$$w_{t,d} = \mathrm{tf}_{t,d} \times \mathrm{idf}_t, \qquad \mathrm{idf}_t = \ln\frac{1+N}{1+\mathrm{df}_t} + 1$$

where *N* is the number of passages and df<sub>t</sub> the number of passages containing *t*. (This is
scikit-learn's "smoothed" IDF: the +1s avoid division by zero and keep every weight positive.)

The score is the **cosine similarity** between the query vector and the passage vector:

$$\cos(\vec q, \vec d) = \frac{\vec q \cdot \vec d}{\lVert\vec q\rVert\,\lVert\vec d\rVert}$$

Because every vector is scaled to length 1 first (**L2 normalisation**), the cosine is simply the dot
product: multiply the weights of shared words and add them up.

### Worked example (computed with the project's TfidfRetriever)

Three tiny passages:

```
d1: "pay off the mortgage early"
d2: "invest the money in stocks"
d3: "mortgage rates and the money"
query: "mortgage early"
```

IDF (N = 3): *the* appears in all 3 → idf = ln(4/4) + 1 = **1.0**; *mortgage* and *money* appear in 2 →
ln(4/3) + 1 = **1.2877**; every other word appears in 1 → ln(4/2) + 1 = **1.6931**.

After L2 normalisation:

| Weight in… | early | mortgage | the | others |
|---|---:|---:|---:|---|
| query | 0.796 | 0.605 |, |, |
| d1 | 0.505 | 0.384 | 0.298 | pay 0.505, off 0.505 |
| d3 |, | 0.406 | 0.315 | and 0.534, money 0.406, rates 0.534 |

Scores (dot product over shared words):

- d1: 0.796 × 0.505 + 0.605 × 0.384 = 0.402 + 0.232 = **0.634**
- d3: 0.605 × 0.406 = **0.246**
- d2: no shared word = **0.000**

Ranking: d1 > d3 > d2. Note that *early* (rarer) contributes more than *mortgage*.

### The weaknesses of TF-IDF (seen in the real app)

For the real query *"What is Sensex?"*: *sensex* has idf 10.35 (only 4 passages contain it), *what* 2.30,
*is* 1.30. The three passages that mention Sensex rank 1 to 3. But rank 4 is the passage **"So: What you do:"**
, it shares only the word *what*, yet scores 0.121 because it is just 4 tokens long, so after normalisation
*what* is a quarter of the whole passage. Three classic flaws:

1. **No term-frequency saturation:** repeating a word keeps adding score linearly.
2. **Length bias of cosine normalisation:** tiny passages containing one query word can outrank long relevant
   ones.
3. **Pure vocabulary matching:** *home loan* cannot match *mortgage*.

BM25 fixes the first two; Dense retrieval fixes the third.

## 2.5 The probabilistic model and BM25

The **probabilistic relevance framework** (Robertson & Spärck Jones) asks: *given what we see in the passage,
how likely is it to be relevant?* Under simplifying assumptions (the Binary Independence Model, extended with
term frequencies and a 2-Poisson model of word occurrence), the ranking function becomes **Okapi BM25**:

$$\mathrm{BM25}(q,d) = \sum_{t \in q} \mathrm{IDF}(t)\cdot
\frac{\mathrm{tf}_{t,d}\,(k_1+1)}{\mathrm{tf}_{t,d} + k_1\left(1 - b + b\,\frac{|d|}{\mathrm{avgdl}}\right)}$$

| Symbol | Meaning | FinSearch value |
|---|---|---|
| tf<sub>t,d</sub> | how often term *t* occurs in passage *d* |, |
| \|d\| | passage length in tokens |, |
| avgdl | average passage length | 138.48 |
| k<sub>1</sub> | **term-frequency saturation**: how fast extra repetitions stop helping | 1.5 |
| b | **length normalisation**: 0 = ignore length, 1 = fully normalise | 0.75 |
| IDF(t) | `log((N − df + 0.5) / (df + 0.5))`, as implemented by `rank_bm25` |, |

Why the fraction is clever:

- With tf = 1, 2, 4, 8, the term part grows as roughly 1.0, 1.4, 1.8, 2.1 (for an average-length passage), it
  **saturates** towards k<sub>1</sub> + 1 = 2.5. Repetition helps, but with diminishing returns.
- A passage longer than average gets a larger denominator, so each occurrence counts a bit less, a long
  passage has more chances to contain a word by accident.

**The IDF floor quirk.** For a word in more than half of all passages, `log((N − df + 0.5)/(df + 0.5))` is
negative. `rank_bm25` replaces such values with ε × (average IDF) = 0.25 × 9.595 = **2.399**. That is why in
FinSearch the very common word *is* gets IDF 2.399, *higher* than the less common *what* (0.986). It is a
documented library behaviour, which is also why our BM25 numbers are not directly comparable with
Lucene-based BM25 in papers.

### Worked example: "What is Sensex?" with BM25

| Passage | Length | Term contributions | BM25 score |
|---|---:|---|---:|
| #79270 | 56 | sensex 12.92 + is 4.24 | **17.16** |
| #137184 | 124 | sensex 9.93 + is 3.55 + what 1.46 | **14.93** |
| #310032 | 346 | sensex 5.65 + is 3.34 + what 1.20 | **10.18** |

The same *sensex* occurrence is worth 12.92 in a 56-token passage but only 5.65 in a 346-token one: that is
length normalisation at work. And the 4-token passage "So: What you do:" that TF-IDF put at rank 4 is **not
even in BM25's top 100**. BM25 still cannot match synonyms, though.

## 2.6 Dense retrieval: matching meaning

**Idea:** train a neural network so that texts with similar meaning get similar vectors, regardless of the
exact words.

- An **encoder** f<sub>θ</sub> maps any text to a fixed-length vector (an **embedding**). FinSearch uses
  **all-MiniLM-L6-v2**: a 6-layer transformer producing **384-dimensional** vectors, pretrained by the
  sentence-transformers project on over a billion sentence pairs (questions and their answers, paraphrases,
  and so on) to put related texts close together.
- This is a **bi-encoder**: the question and the passage are encoded *separately*. That is what makes it
  practical: all 57,638 passages are encoded once, offline; at query time only the short question is encoded.
- Similarity is the cosine between the two vectors; since we L2-normalise them, it is a dot product.

$$\mathrm{score}(q,d) = \cos\big(f_\theta(q), f_\theta(d)\big)$$

### Worked example

Measured with the project's MiniLM model:

| Pair | Cosine |
|---|---:|
| "home loan" vs "mortgage" | **0.719** |
| "home loan" vs "dividend" | 0.136 |

No shared letters, yet *home loan* and *mortgage* are close. For *"Is it smart to clear my home loan early?"*
Dense's top results are #188672 *"Many mortgages penalize early payment…"* (cos 0.629), #243065 (0.603), and
#420441 *"Disclosure: I work for Wells Fargo Home Mortgage…"* (0.586). BM25's second result for the same
question is a passage about Amazon voice assistants, because it matched the words *smart* and *home*.

### What dense retrieval costs and where it fails

- **Encoding cost:** encoding all passages took **41 minutes** on a laptop CPU (cached afterwards).
- **Truncation:** MiniLM reads at most 256 word-pieces; the rest of a long passage is ignored.
- **Blurring exact terms:** rare tokens (tickers, form numbers, product names like *EWU*, jargon like
  *cost basis*) can be under-represented, because the model maps text to "general meaning".
- **No training on FiQA:** we use the model as published, so it is not specialised to finance.

## 2.7 Lexical vs semantic: complementary evidence

| | Lexical (TF-IDF, BM25) | Semantic (Dense) |
|---|---|---|
| Representation | sparse, one dimension per word (80,426) | dense, 384 learned dimensions |
| Matches | exact tokens | meaning, paraphrases |
| Strong on | names, numbers, rare jargon | conversational questions, synonyms |
| Weak on | vocabulary mismatch | exact identifiers, very specific terms |
| Needs training? | no (only corpus statistics) | pretrained neural network |

In FinSearch, BM25 and Dense share on average only about **10% of their top-10 results** (Jaccard 0.095).
They find *different* passages, which is exactly the condition under which combining them can help.

## 2.8 Fusion: combining two rankings

**Hybrid retrieval** runs both retrievers and merges their candidate lists. The difficulty: BM25 scores are
unbounded (17.16 above) while cosines lie in [−1, 1]. You cannot simply add them. Two standard solutions:

### Reciprocal Rank Fusion (RRF)

Ignore the scores; use only positions:

$$\mathrm{RRF}(d) = \sum_{r \in \{\text{BM25},\,\text{Dense}\}} \frac{1}{k + \mathrm{rank}_r(d)}$$

A passage ranked #1 by BM25 and #3 by Dense, with k = 5, gets 1/6 + 1/8 = 0.292. A passage only in one list
gets only that list's term. The constant *k* controls how much the very top positions dominate (small k = top
ranks matter much more). RRF is simple and needs no score calibration, but it gives both lists an **equal
vote**.

### Weighted score fusion

Rescale each list's scores to [0, 1] with **min-max normalisation** per query, then mix:

$$\hat s(d) = \frac{s(d) - \min s}{\max s - \min s}, \qquad
\mathrm{score}(d) = \alpha\,\hat s_{\mathrm{BM25}}(d) + (1-\alpha)\,\hat s_{\mathrm{Dense}}(d)$$

α is the lexical share. α = 0 is pure Dense; α = 1 is pure BM25. In FinSearch α = 0.4 was chosen on the dev
split (0.3 in the original version). This lets a weaker but complementary model contribute in proportion, and it is the best model in the
project. Chapter 5 explains both in full detail.

## 2.9 How do we know which model is better? (evaluation in brief)

1. Take a **test collection**: questions + passages + human relevance judgments.
2. Run every model on every test question.
3. Compare each ranking with the judgments using **metrics** such as Precision@k, Recall@k, MRR, MAP and nDCG
   (Chapter 6 works through each one by hand).
4. **Average** over all questions (each question counts equally: "macro-averaging").
5. Use a **significance test** to check whether the difference between two models is larger than what random
   variation in the question sample would produce.

Two rules keep this honest:

- **Never let the answer key into the model** (label leakage would make the scores meaningless).
- **Never tune on the test set.** Make choices on a separate development (dev) split; report the test split
  once.

## 2.10 Where this project sits in the IR syllabus

| Syllabus topic | Where it appears in FinSearch |
|---|---|
| Tokenization, text processing | `src/preprocessing.py` (§2.2) |
| Inverted index, sparse representations | TF-IDF matrix, BM25 inverted index with postings (§2.3, `bm25.py`) |
| Vector space model, TF-IDF, cosine | `TfidfRetriever` (§2.4) |
| Probabilistic retrieval, BIM, Okapi BM25 | `BM25Retriever` (§2.5) |
| Embeddings, neural retrieval | `DenseRetriever` (§2.6) |
| Rank aggregation / data fusion | `HybridRetriever`: RRF and weighted fusion (§2.8) |
| Test collections and relevance judgments | FiQA qrels (Chapter 3) |
| Precision, Recall, F-measure, MRR, MAP, nDCG | `src/evaluation/metrics.py` (Chapter 6) |
| Statistical significance in IR evaluation | `src/evaluation/analysis.py` (Chapter 6) |
| Efficiency: indexing vs query time | timing in every report, warmed-up latency benchmark (Chapter 7) |
| Hyperparameter tuning on a dev split | preprocessing ablation, BM25 grid, fusion sweep (Chapter 7) |

Not implemented: Boolean retrieval, index compression, PageRank and link analysis, relevance feedback, query
expansion, learning to rank, retrieval-augmented generation.
