# Future phases — not implemented

The common corpus-only constructor and `retrieve(query, k)` contract can support query likelihood, LSI, pLSI and LDA models. A later service layer could compare or combine independent rankings using weighted fusion or RRF. Learning to Rank and cross-encoder reranking require explicit training/development protocols. Query expansion, relevance feedback and RAG need separate evaluation criteria; answer generation is not part of this system.

ANN indexes, compression, WAND and TAAT/DAAT experiments would require separate accuracy/latency benchmarks against the current exact dense baseline. PageRank/HITS would require a justified graph source; FiQA does not supply a citation graph. None of these methods, tuning experiments or placeholders are included in Phase 1.
