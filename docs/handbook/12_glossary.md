# 12. Glossary

| Term | Meaning |
|---|---|
| **Ad-hoc retrieval** | Ranking a fixed collection for arbitrary, previously unseen queries. |
| **AppTest** | Streamlit's testing framework; runs the real app script headlessly so tests can click and type. |
| **avgdl** | Average document (passage) length in tokens; 138.48 in FiQA. Used by BM25's length normalisation. |
| **b (BM25)** | Length-normalisation strength, 0–1; 0.75 here. |
| **BEIR** | Benchmarking-IR: a collection of 18 retrieval datasets in one format, used for zero-shot evaluation. |
| **Bi-encoder** | Neural model that encodes query and passage separately into vectors; enables pre-computing passage vectors. |
| **BM25 (Okapi BM25)** | Probabilistic lexical ranking function with IDF, term-frequency saturation and length normalisation. |
| **Bonferroni correction** | Dividing the significance threshold by the number of comparisons (0.05/10 = 0.005) to limit false alarms. |
| **Candidate (fusion)** | A passage proposed by a component retriever's top-100 list, eligible for fusion. |
| **Content-addressed cache** | A cache whose key is a hash of everything that determines its content, so stale data cannot be reused. |
| **Corpus** | The searchable collection; 57,638 FiQA passages. |
| **Cosine similarity** | Dot product of two vectors divided by their lengths; 1 = same direction. |
| **Cranfield paradigm** | Evaluating systems on a fixed test collection with relevance judgments. |
| **Cross-encoder** | Model that reads query and passage together to score relevance; accurate but slow; used for reranking. Not implemented here. |
| **Cutoff (k)** | Number of top results a metric considers: 1, 3, 5, 10, 20, 100. |
| **DCG / IDCG** | Discounted cumulative gain of a ranking / of the ideal ranking. |
| **Dense retrieval** | Retrieval by similarity of learned dense vectors (embeddings). |
| **Dev split** | Development questions (500) used to choose settings; never for reporting. |
| **df (document frequency)** | Number of passages containing a term. |
| **Embedding** | A learned fixed-length vector representing a text; 384 dimensions for MiniLM. |
| **ε (BM25 epsilon)** | rank_bm25's floor factor: negative IDFs become ε × average IDF (0.25 × 9.595 = 2.399). |
| **Exact search** | Scoring every passage (no approximation). Used for all models here. |
| **F1@k** | Harmonic mean of Precision@k and Recall@k, per question then averaged. |
| **FiQA-2018** | Financial Opinion Mining and Question Answering challenge; Task 2 is the passage-retrieval dataset used. |
| **Fusion (hybrid retrieval)** | Combining the rankings or scores of several retrievers into one ranking. |
| **IDF** | Inverse document frequency: rarer terms get higher weight. |
| **Inverted index** | Map from each term to the passages containing it. |
| **Jaccard overlap** | \|A ∩ B\| / \|A ∪ B\| of two result sets; used to measure model agreement. |
| **k1 (BM25)** | Term-frequency saturation parameter; 1.5 here. |
| **Label leakage** | Relevance judgments influencing a model's ranking, which would invalidate evaluation. Prevented and tested. |
| **Lexical retrieval** | Retrieval by exact word matching (TF-IDF, BM25). |
| **Macro-average** | Mean of per-question metric values; each question weighs equally. |
| **MAP@k** | Mean average precision: precision at each relevant hit, divided by all relevant passages, averaged. |
| **Min-max normalisation** | Rescaling a list's scores to [0, 1] using its minimum and maximum. |
| **MiniLM (all-MiniLM-L6-v2)** | The 6-layer sentence-transformers encoder used for Dense retrieval. |
| **MRR@k** | Mean reciprocal rank of the first relevant passage (0 if none in the top k). |
| **nDCG@k** | Normalised discounted cumulative gain; the primary metric. 1 = ideal ordering. |
| **p-value** | Probability of a difference at least this large if the two models were truly equal. |
| **p95 latency** | 95% of queries were faster than this. |
| **Paired randomization test** | Significance test that randomly flips the sign of per-question differences to simulate "no difference". |
| **Passage** | One FiQA answer text (FiQA calls them documents). |
| **Pinned revision** | An exact, immutable model version (commit hash) on the Hugging Face Hub. |
| **Precision@k** | Fraction of the top k that is relevant (always divided by k). |
| **pytrec_eval** | Python binding of trec_eval, the reference IR evaluation tool. |
| **Qrels** | Query relevance judgments: the answer key. |
| **Query** | A user's question. |
| **Recall@k** | Fraction of all relevant passages found in the top k. |
| **Relevance (binary)** | A passage either answers the question (1) or not (0). |
| **Reranking** | Re-scoring a short candidate list with a more expensive model. Future work. |
| **RRF** | Reciprocal rank fusion: Σ 1/(k + rank). k = 5 here. |
| **Saturation** | Diminishing returns from repeating a term (BM25's k1). |
| **Semantic retrieval** | Retrieval by meaning, via embeddings. |
| **Smoke run** | A quick run on a few questions (`--max-queries`) to check the pipeline; labelled, never reported. |
| **Sparse vector** | A vector with mostly zeros, stored efficiently; TF-IDF representations. |
| **Stopwords** | Very common words (*the, is, what*). Not removed by default here. |
| **Test split** | Held-out questions (648) evaluated once for all reported results. |
| **TF (term frequency)** | How often a term occurs in a passage. |
| **TF-IDF** | Term frequency × inverse document frequency weighting, compared with cosine similarity. |
| **Token / tokenization** | A unit of text (here: a lowercase word) / cutting text into tokens. |
| **Top-k** | The k highest-scoring passages. |
| **Truncation (256 word-pieces)** | MiniLM ignores text beyond its maximum input length. |
| **Vocabulary** | The set of distinct tokens in the corpus; 80,426. |
| **Vocabulary mismatch** | When a question and its answer express the same idea with different words — the core challenge of FiQA. |
| **Weighted fusion** | α · normalised BM25 + (1 − α) · normalised Dense; α = 0.3 here. |
| **Word-piece** | Sub-word unit used by transformer tokenizers. MiniLM's tokenizer splits *mortgages* → *mortgage* + *##s*, *refinancing* → *ref* + *##ina* + *##nc* + *##ing*, and *Sensex* → *sense* + *##x*. |
| **Zero-shot** | Using a model on a dataset it was not trained or tuned on; BEIR's evaluation setting. |
