# Future work: not implemented

Hybrid fusion, dev tuning of preprocessing, BM25 and fusion, and an inverted-index BM25 are implemented and evaluated; see `docs/RESULTS.md`. The items below are not.

- **Reranking.** Weighted-fusion Recall@100 is 0.72 while nDCG@10 is 0.40, so a cross-encoder reranking the top-100 fused candidates has substantial headroom. It needs an explicit dev protocol and adds per-query cost.
- **Domain adaptation.** Fine-tuning the bi-encoder on the FiQA train split (5,500 judged questions, currently unused) is the obvious next experiment; it must keep dev and test untouched.
- **The 159 test questions no model answers** (174 with the original settings). No model places a relevant passage in its top-10 for these questions (Query explorer → "Every model misses"). Query expansion, pseudo-relevance feedback or passage splitting for long answers (the encoder truncates at 256 tokens) are candidates.
- **Classical models.** The common corpus-only constructor and `retrieve(query, k)` contract can support query likelihood with Dirichlet smoothing, LSI, pLSI and LDA.
- **Efficiency.** ANN indexes (HNSW, IVF) for the dense model, and dynamic pruning (WAND/MaxScore) for the inverted-index BM25. A finance-aware stopword list that keeps negations and words such as *interest*. Both need accuracy/latency benchmarks against the current exact search.
- **Answer generation (RAG).** It needs separate evaluation of generated answers; this system returns passages only. PageRank/HITS would need a justified graph source, which FiQA does not supply.
